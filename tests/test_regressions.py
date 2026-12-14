"""Small CPU regressions; no external datasets or checkpoints are required."""

import contextlib
import io
import logging
import pickle
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src_R2MP"))
from run import parse_args, runtime_args, VARIANTS
from data_loader import EADataLoader
from encoder.EntityEncoder import EntityEncoder
from experiment import Experiment

torch.set_num_threads(2)


def make_fixture(root):
    """Write two disjoint 24-entity KGs with disjoint alignment splits."""
    p = Path(root) / "Toy/left_right"
    p.mkdir(parents=True)
    n = 24
    mappings = {
        "entity2id_1": {str(i): i for i in range(n)},
        "entity2id_2": {str(i): i + n for i in range(n)},
        "relation2id_1": {f"r{i}": i for i in range(3)},
        "relation2id_2": {f"s{i}": i + 3 for i in range(3)},
    }
    with (p / "id_mappings.pkl").open("wb") as f:
        pickle.dump(mappings, f)
    for side in (0, 1):
        triples = np.array(
            [
                [i + side * n, (i + j) % 3 + side * 3, (i + j + 1) % n + side * n]
                for i in range(n)
                for j in range(2)
            ],
            dtype=np.int64,
        )
        np.save(p / f"triples_id_{side + 1}.npy", triples)
    pairs = np.array([[i, i + n] for i in range(n)], dtype=np.int64)
    np.save(p / "alignment_pairs.npy", pairs)
    fold = p / "5fold/1"
    fold.mkdir(parents=True)
    for name, links in [
        ("train", pairs[:12]),
        ("valid", pairs[12:18]),
        ("test", pairs[18:]),
    ]:
        np.save(fold / f"{name}_links.npy", links)
    return p


class Regressions(unittest.TestCase):
    def test_oom_retry_does_not_repeat_updates(self):
        experiment = Experiment.__new__(Experiment)
        experiment.args = SimpleNamespace(
            train_batch_size=4, logger=logging.getLogger("test")
        )
        experiment.train_loaders = [
            SimpleNamespace(train_links=np.array([[i, i + 8] for i in range(8)]))
        ]
        experiment.model = Mock()
        experiment.scheduler = Mock()
        experiment.t_time = 0
        seen = []
        calls = []

        def step(links, loader):
            calls.append(len(links))
            if len(calls) == 2:
                raise RuntimeError("CUDA out of memory")
            seen.extend(links[:, 0].tolist())
            return 1.0

        experiment._train_step = step
        with (
            patch("experiment.random.shuffle"),
            patch(
                "experiment.np.random.permutation", side_effect=lambda n: np.arange(n)
            ),
        ):
            experiment.train_batch(finetune=True, max_step=None)
        self.assertEqual(seen, list(range(8)))
        self.assertEqual(calls, [4, 4, 2, 2])
        self.assertEqual(experiment.args.train_batch_size, 2)
        experiment.scheduler.step.assert_called_once()

    def test_high_degree_relation_graph(self):
        # 256 shared heads used to wrap to zero in the int8 co-occurrence matrix.
        kg1 = np.array([[i, r, 300] for i in range(256) for r in (0, 1)])
        kg2 = np.array([[400, 2, 401]])
        graph = EADataLoader.merge_kgs_and_build_relation_graph(
            SimpleNamespace(relation2inverse={}),
            kg1,
            kg2,
            np.empty((0, 2), dtype=np.int64),
        )
        edges = {
            (*pair, int(kind))
            for pair, kind in zip(graph["edge_index"].tolist(), graph["edge_type"])
        }
        self.assertIn((0, 1, 0), edges)
        self.assertIn((1, 0, 0), edges)
        self.assertFalse(any(a == b and kind in (0, 3) for a, b, kind in edges))

    def test_variants_validation_and_backward(self):
        with tempfile.TemporaryDirectory() as root:
            p = make_fixture(root)
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    args = runtime_args(
                        parse_args(
                            [
                                "train",
                                "--cpu",
                                "--datasets",
                                "Toy#left_right",
                                "--data-root",
                                root,
                                "--variant",
                                variant,
                            ]
                        )
                    )
                    args.logger = logging.getLogger("test")
                    loader = EADataLoader(str(p), args=args)
                    for a, b in zip(
                        loader.get_relation_index(mode="train"),
                        loader.get_relation_index(mode="valid"),
                    ):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                    model = EntityEncoder(args)
                    # Evaluation must not require access to gold target labels.
                    scores = model.encode_entities_with_alignment(
                        loader.test_links[:2, 0], loader, mode="test"
                    )[0]
                    self.assertEqual(tuple(scores.shape), (2, 48))
                    self.assertTrue(torch.isfinite(scores).all())
                    train = loader.train_links[:2]
                    scores = model.encode_entities_with_alignment(
                        train[:, 0], loader, objs=train[:, 1], mode="train"
                    )[0]
                    scores.sum().backward()
                    self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_invalid_cli(self):
        cases = [
            ["train", "--variant", "single_role"],
            ["finetune", "--datasets", "Toy#left_right"],
            ["train", "--alpha", "nan"],
            ["train", "--datasets", "../Toy#left_right"],
        ]
        for args in cases:
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                parse_args(args)
            self.assertEqual(error.exception.code, 2)

    def test_isolated_entities(self):
        with tempfile.TemporaryDirectory() as root:
            p = make_fixture(root)
            for side, isolated in [(1, 23), (2, 47)]:
                triples = np.load(p / f"triples_id_{side}.npy")
                np.save(
                    p / f"triples_id_{side}.npy",
                    triples[(triples[:, 0] != isolated) & (triples[:, 2] != isolated)],
                )
            args = runtime_args(
                parse_args(
                    [
                        "train",
                        "--cpu",
                        "--datasets",
                        "Toy#left_right",
                        "--data-root",
                        root,
                    ]
                )
            )
            args.logger = logging.getLogger("test")
            loader = EADataLoader(str(p), args=args)
            self.assertEqual(loader.M_sub.shape[1], loader.entity_num)
            nodes, _, _ = loader.get_neighbors(torch.tensor([[0, 47]]))
            self.assertIn([0, 47], nodes.tolist())


if __name__ == "__main__":
    unittest.main()
