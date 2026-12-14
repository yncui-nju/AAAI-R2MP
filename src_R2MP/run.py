"""R2MP training, evaluation and finetuning entry point."""

import argparse
import json
import logging
import math
from pathlib import Path
import re
import sys
from datetime import datetime
from uuid import uuid4
from paper_protocol import PRETRAIN_DATASETS, EVALUATION_DATASETS

VARIANTS = ("full", "no_role_initialization", "no_role_pair_channels", "random_groups")
ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "evaluate", "finetune"])
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="CUDA device index (default: 1); use --gpu 0 on a single-GPU host",
    )
    p.add_argument("--cpu", action="store_true")
    p.add_argument(
        "--datasets",
        nargs="+",
        help="Collection#Dataset; evaluate defaults to all 29 paper datasets",
    )
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets/processed_data")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "results/r2mp_clean")
    p.add_argument("--epochs", type=int)
    p.add_argument("--train-batch-size", type=int, default=32)
    p.add_argument("--test-batch-size", type=int, default=32)
    p.add_argument("--max-step", type=int)
    p.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Role granularity sensitivity (Figure 3)",
    )
    p.add_argument(
        "--anchor-ratio",
        type=float,
        default=1.0,
        help="Visible training anchors (Figure 4)",
    )
    p.add_argument(
        "--anchor-sensitivity",
        action="store_true",
        help="Use the Figure 4 anchor protocol, including its ratio=1 control",
    )
    p.add_argument("--strict-deterministic", action="store_true")
    a = p.parse_args(argv)
    if a.train_batch_size < 1 or a.test_batch_size < 1:
        p.error("batch sizes must be positive")
    if not math.isfinite(a.alpha) or a.alpha <= 0 or not 0 < a.anchor_ratio <= 1:
        p.error("alpha must be positive and anchor ratio must be in (0,1]")
    if a.epochs is not None and a.epochs < 1:
        p.error("epochs must be positive")
    if a.max_step is not None and a.max_step < 1:
        p.error("max-step must be positive")
    if a.command in ("evaluate", "finetune") and a.checkpoint is None:
        p.error(a.command + " requires --checkpoint")
    if a.command == "finetune" and (not a.datasets):
        p.error("finetune requires target --datasets")
    if a.command == "finetune" and len(a.datasets) != 1:
        p.error("finetune one target per invocation to keep checkpoints independent")
    if a.gpu < 0:
        p.error("gpu index must be non-negative")
    for name in a.datasets or []:
        parts = name.split("#")
        if (
            len(parts) != 2
            or not all(parts)
            or any("/" in x or "\\" in x or x in (".", "..") for x in parts)
        ):
            p.error(
                "datasets must use Collection#Dataset, without directory separators"
            )
    return a


def runtime_args(a):
    import torch

    a.device = torch.device("cpu" if a.cpu else f"cuda:{a.gpu}")
    if not a.cpu and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable; use --cpu explicitly")
    if not a.cpu and a.gpu >= torch.cuda.device_count():
        raise ValueError(f"GPU {a.gpu} does not exist; choose an available CUDA index")
    a.hidden_dim = 32
    a.attn_dim = 5
    a.n_layer = 6
    a.n_relation_encoder_layer = 6
    a.act = "idd"
    a.dropout = 0.0
    a.K = 2
    a.lr = 0.0005
    a.lamb = 0.0001
    a.decay_rate = 0.995
    a.fold_id = 1
    a.entity_group_relation_scale = a.alpha
    a.entity_group_mode = "random" if a.variant == "random_groups" else "structural"
    a.group_anchor_init = "False" if a.variant == "no_role_initialization" else "True"
    a.case_cluster_sameas = "none" if a.variant == "no_role_pair_channels" else "shared"
    a.train_anchor_visible_ratio = a.anchor_ratio
    a.test_anchor_source = (
        "train_only"
        if a.anchor_sensitivity or a.anchor_ratio < 1
        else "train_plus_valid"
    )
    a.n_epochs = a.epochs or (5 if a.command == "finetune" else 100)
    if a.command == "finetune" and a.max_step is None:
        a.max_step = 1000
    datasets = a.datasets or (
        PRETRAIN_DATASETS if a.command == "train" else EVALUATION_DATASETS
    )
    a.dataset_names = list(datasets)
    paths = []
    for d in datasets:
        collection, name = d.split("#", 1)
        path = (a.data_root / collection / name).resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        paths.append(str(path))
    a.train_dirs = paths if a.command != "evaluate" else None
    a.valid_dirs = paths if a.command == "train" else None
    a.test_dirs = paths
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.checkpoint is not None:
        a.checkpoint = a.checkpoint.resolve()
        if not (a.checkpoint / "model_best.tar").is_file():
            raise FileNotFoundError(a.checkpoint / "model_best.tar")
    a = runtime_args(a)
    import torch
    from experiment import Experiment
    from utils import seed_everything

    seed_everything(a.seed, a.strict_deterministic)
    tag = f"{a.command}_{a.variant}_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    run = a.output.resolve() / tag
    run.mkdir(parents=True, exist_ok=False)
    config = {
        k: str(v) if isinstance(v, (Path, torch.device)) else v
        for k, v in vars(a).items()
    }
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(run / "run.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    a.logger = logging.getLogger("r2mp")
    checkpoint_dir = run / "checkpoint"
    checkpoint_dir.mkdir()
    experiment = Experiment(a)
    if a.checkpoint is not None:
        experiment.load_checkpoint(str(a.checkpoint))
    if a.command == "train":
        best = -float("inf")
        for epoch in range(a.n_epochs):
            mrr, text, loss = experiment.train_batch(max_step=a.max_step)
            a.logger.info("epoch=%d loss=%s %s", epoch, loss, text)
            if mrr > best:
                best = mrr
                experiment.save_model(True, epoch, str(checkpoint_dir))
        result = {"best_valid_mrr": best}
    else:
        if a.command == "finetune":
            for epoch in range(a.n_epochs):
                _, _, loss = experiment.train_batch(finetune=True, max_step=a.max_step)
                a.logger.info("epoch=%d loss=%s", epoch, loss)
            experiment.save_model(True, a.n_epochs, str(checkpoint_dir))
            experiment.train_loaders = None
            experiment.optimizer = None
            experiment.scheduler = None
            experiment.model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results = []
        for name, path in zip(a.dataset_names, a.test_dirs):
            from data_loader import EADataLoader

            experiment.test_loaders = [EADataLoader(path, fold_id=1, args=a)]
            mrr, text = experiment.evaluate("test")
            results.append(
                {
                    "dataset": name,
                    "mrr": mrr,
                    "metrics": dict(
                        (
                            (k, float(v))
                            for k, v in re.findall(
                                "(MRR|H@1|H@3|H@5|H@10):([0-9.]+)", text
                            )
                        )
                    ),
                }
            )
            (run / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
            experiment.test_loaders = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        result = {"datasets": len(results), "results": results}
    (run / "effective_config.json").write_text(
        json.dumps(
            {
                **config,
                "train_batch_size": a.train_batch_size,
                "test_batch_size": a.test_batch_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (run / "completed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT_DIRECTORY", run)


if __name__ == "__main__":
    main()
