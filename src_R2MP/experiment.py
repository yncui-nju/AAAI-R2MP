import torch
import time
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from encoder.EntityEncoder import EntityEncoder
from utils import cal_ranks, cal_performance
import os, random
from tqdm import tqdm
from torch.nn import init
import sys
import numpy as np
from data_loader import EADataLoader


class Experiment(object):
    def __init__(self, args):
        self.args = args
        if args.train_dirs is not None:
            self.train_loaders = [
                EADataLoader(train_dir, fold_id=getattr(args, "fold_id", 1), args=args)
                for train_dir in args.train_dirs
            ]
        else:
            self.train_loaders = None
        if args.valid_dirs is not None:
            self.valid_loaders = [
                EADataLoader(valid_dir, fold_id=getattr(args, "fold_id", 1), args=args)
                for valid_dir in args.valid_dirs
            ]
        else:
            self.valid_loaders = None
        self.model = EntityEncoder(self.args)
        for name, param in self.model.named_parameters():
            if "weight" in name:
                try:
                    init.xavier_uniform_(param.data)
                except ValueError:
                    pass
            elif "bias" in name:
                init.constant_(param.data, 0)
        self.num_params = sum(
            (p.numel() for p in self.model.parameters() if p.requires_grad)
        )
        self.args.logger.info("Number of parameters: {}".format(self.num_params))
        self.model.to(self.args.device)
        self.optimizer = Adam(
            self.model.parameters(), lr=args.lr, weight_decay=args.lamb
        )
        self.scheduler = ExponentialLR(self.optimizer, args.decay_rate)
        self.t_time = 0

    def save_model(self, is_best=False, epoch=0, save_path=""):
        """Write model_best.tar when selected, including model weights, optimizer state, epoch, and variant."""
        checkpoint_dict = dict()
        checkpoint_dict["state_dict"] = self.model.state_dict()
        checkpoint_dict["optimizer_state_dict"] = self.optimizer.state_dict()
        checkpoint_dict["epoch_id"] = epoch
        checkpoint_dict["variant"] = self.args.variant
        if is_best:
            print("Saving Best Model to {}/model_best.tar".format(save_path))
            out_tar = os.path.join(save_path, "model_best.tar")
            torch.save(checkpoint_dict, out_tar)

    def load_checkpoint(self, input_file):
        """Load every active parameter; tolerate only known retired checkpoint keys."""
        path = os.path.join(input_file, "model_best.tar")
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("variant", self.args.variant) != self.args.variant:
            raise ValueError("checkpoint variant does not match --variant")
        state = checkpoint["state_dict"]
        expected = self.model.state_dict()
        retired = (
            "hidden_map.",
            "hidden_map2.",
            "gate.",
            "similarity_layer.",
            "case_relation_reader.",
        ) + tuple(
            "entity_gnn_layers.%d.Wqr_attn." % i for i in range(self.args.n_layer)
        )
        unexpected = [
            key for key in state if key not in expected and not key.startswith(retired)
        ]
        if unexpected:
            raise ValueError(
                "Unrecognized checkpoint parameters: " + ", ".join(unexpected)
            )
        self.model.load_state_dict({key: state[key] for key in expected}, strict=True)
        self.args.logger.info("Loaded checkpoint: %s", path)

    def _train_step(self, triple, now_loader):
        """Run one update; release batch-local tensors before the next forward pass."""
        triple = triple.astype(np.int64)
        subs = triple[:, 0]
        objs = triple[:, 1]
        if random.random() > 0.5:
            source = subs
            target = objs
            order = True
            source_kg = "kg1"
        else:
            source = objs
            target = subs
            order = False
            source_kg = "kg2"
        scores_all, source_kg_entities, target_kg_entities, hidden_kg1 = (
            self.model.encode_entities_with_alignment(
                source, now_loader, objs=target, kg_name=source_kg, mode="train"
            )
        )
        pos_scores = scores_all[
            [
                torch.arange(len(scores_all)).to(self.args.device),
                torch.LongTensor(target).to(self.args.device),
            ]
        ]
        scores = scores_all
        valid_samples = torch.nonzero(pos_scores != 0).squeeze()
        scores = scores[valid_samples]
        pos_scores = pos_scores[valid_samples]
        if len(scores.shape) == 1:
            scores = scores.unsqueeze(0)
        scores = scores[:, target_kg_entities if order else source_kg_entities]
        max_n = torch.max(scores, 1, keepdim=True)[0]
        loss = torch.mean(
            -pos_scores + max_n + torch.log(torch.sum(torch.exp(scores - max_n), 1))
        )
        loss.backward()
        self.optimizer.step()
        for p in self.model.parameters():
            X = p.data.clone()
            flag = X != X
            X[flag] = np.random.random()
            p.data.copy_(X)
        return loss.item()

    def _rank_batch(self, loader, batch_links, mode):
        """Return CPU ranks so evaluation does not retain the previous batch graph."""
        entity1_ids = batch_links[:, 0]
        entity2_ids = batch_links[:, 1]
        subs = entity1_ids
        objs = entity2_ids
        scores_all, source_kg_entities, target_kg_entities, hidden_kg1 = (
            self.model.encode_entities_with_alignment(
                subs, loader, objs=objs, kg_name="kg1", mode=mode
            )
        )
        scores = scores_all
        scores[:, target_kg_entities] += 1000000
        links = torch.from_numpy(loader.train_links).to(self.args.device)
        filt = torch.cat([links[:, 0], links[:, 1]])
        scores[:, filt] -= 2000000
        objs = torch.from_numpy(objs).to(self.args.device)
        ranks = cal_ranks(scores, objs)
        ranks = ranks.cpu().numpy()
        return list(ranks)

    def train_batch(self, finetune=False, max_step=1000):
        """Train an epoch, splitting only the failed batch when CUDA runs out of memory."""
        for loader in self.train_loaders:
            loader.train_links = loader.train_links[
                np.random.permutation(len(loader.train_links))
            ]
        initial_batch_size = self.args.train_batch_size
        batches = [
            (j, start, min(start + initial_batch_size, len(loader.train_links)))
            for j, loader in enumerate(self.train_loaders)
            for start in range(0, len(loader.train_links), initial_batch_size)
        ]
        random.shuffle(batches)
        epoch_loss = 0.0
        count_step = 0
        started = time.time()
        self.model.train()
        for j, start, end in tqdm(batches, ncols=100, position=0, leave=True):
            loader = self.train_loaders[j]
            while start < end and (max_step is None or count_step < max_step):
                stop = min(start + self.args.train_batch_size, end)
                self.model.zero_grad(set_to_none=True)
                try:
                    loss = self._train_step(loader.train_links[start:stop], loader)
                except RuntimeError as error:
                    if (
                        "CUDA out of memory" not in str(error)
                        or self.args.train_batch_size <= 1
                    ):
                        raise
                    self.args.train_batch_size = max(1, self.args.train_batch_size // 2)
                    self.args.logger.warning(
                        "CUDA OOM: train batch size reduced to %d",
                        self.args.train_batch_size,
                    )
                    self.model.zero_grad(set_to_none=True)
                    # The failed step frame is released when this handler exits.
                    continue
                epoch_loss += loss
                count_step += 1
                start = stop
            if max_step is not None and count_step >= max_step:
                break
        self.scheduler.step()
        self.t_time += time.time() - started
        valid_mrr, out_str = (0, 0) if finetune else self.evaluate(mode="valid")
        return valid_mrr, out_str, epoch_loss

    def evaluate(self, mode="test"):
        if mode == "valid":
            loaders = self.valid_loaders
        elif mode == "test":
            loaders = self.test_loaders
        elif mode == "train":
            loaders = self.train_loaders
        else:
            raise ValueError("evaluation mode error")
        v_mrr_list = []
        out_str_list = []
        with torch.no_grad():
            for loader in loaders:
                if mode == "train":
                    eval_links = loader.train_links
                elif mode == "valid":
                    eval_links = loader.valid_links
                elif mode == "test":
                    eval_links = loader.test_links
                    if len(eval_links) > 10000:
                        eval_links = eval_links[
                            np.random.permutation(len(eval_links))[:10000]
                        ]
                else:
                    eval_links = loader.train_links
                success = False
                while not success:
                    try:
                        batch_size = (
                            self.args.test_batch_size
                            if hasattr(self.args, "test_batch_size")
                            else 128
                        )
                        n_data = len(eval_links)
                        if n_data == 0:
                            raise ValueError(f"{loader.name}: {mode} split is empty")
                        n_batch = n_data // batch_size + int(n_data % batch_size > 0)
                        self.model.eval()
                        i_time = time.time()
                        ranking = []
                        for i in tqdm(
                            range(n_batch), ncols=100, position=0, leave=True
                        ):
                            start = i * batch_size
                            end = min(n_data, (i + 1) * batch_size)
                            batch_links = eval_links[start:end]
                            ranking += self._rank_batch(loader, batch_links, mode)
                        ranking = np.array(ranking)
                        v_mrr, v_h1, v_h3, v_h5, v_h10 = cal_performance(ranking)
                        i_time = time.time() - i_time
                        self.args.logger.info(
                            loader.name
                            + " MRR:%.4f H@1:%.4f H@3:%.4f H@5:%.4f H@10:%.4f[TIME] train:%.4f inference:%.4f\n"
                            % (v_mrr, v_h1, v_h3, v_h5, v_h10, self.t_time, i_time)
                        )
                        print(
                            loader.name
                            + " MRR:%.4f H@1:%.4f H@3:%.4f H@5:%.4f H@10:%.4f[TIME] train:%.4f inference:%.4f\n"
                            % (v_mrr, v_h1, v_h3, v_h5, v_h10, self.t_time, i_time)
                        )
                        out_str = (
                            loader.name
                            + " MRR:%.4f H@1:%.4f H@3:%.4f H@5:%.4f H@10:%.4f[TIME] train:%.4f inference:%.4f\n"
                            % (v_mrr, v_h1, v_h3, v_h5, v_h10, self.t_time, i_time)
                        )
                        v_mrr_list.append(v_mrr.item())
                        out_str_list.append(out_str)
                        success = True
                    except RuntimeError:
                        if "CUDA out of memory" in str(sys.exc_info()[1]):
                            print("CUDA out of memory, try to reduce batch size")
                            if loader.args.test_batch_size <= 1:
                                print("CUDA out of memory at minimum test batch size 1")
                                raise
                            loader.args.test_batch_size = max(
                                1, loader.args.test_batch_size // 2
                            )
                            print("batch size reduced to", loader.args.test_batch_size)
                        else:
                            print("Unexpected error:", sys.exc_info()[0])
                            raise
        v_mrr = np.mean(v_mrr_list)
        out_str = "".join(out_str_list)
        return (v_mrr, out_str)
