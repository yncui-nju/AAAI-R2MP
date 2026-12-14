# AAAI-R2MP

Code for **SameAs Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models**.

R2MP constructs structural roles from relation-incidence patterns, instantiates role embeddings under each query's relation context, and uses role-pair channels for cross-KG message passing.

## Installation

The code has been checked with Python 3.9, PyTorch 2.1.0, and CUDA 11.8. Create an environment, install the matching PyTorch and `torch-scatter` wheels, then install the remaining requirements:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install torch-scatter==2.1.2 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
python -m pip install -r src_R2MP/requirements.txt
```

For CPU, use the PyTorch `cpu` index and the `torch-2.1.0+cpu.html` scatter wheel page. See the official [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/) and [extension wheel instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for other supported combinations.

## Data

Place processed datasets under `datasets/processed_data/<Collection>/<Dataset>/`, or select another root with `--data-root`. The dataset identifier is `Collection#Dataset`.

```text
datasets/processed_data/OpenEA/D_W_15K_V1/
├── id_mappings.pkl
├── triples_id_1.npy
├── triples_id_2.npy
├── alignment_pairs.npy
└── 5fold/1/
    ├── train_links.npy
    ├── valid_links.npy
    └── test_links.npy
```

The pickle contains dictionaries `entity2id_1`, `entity2id_2`, `relation2id_1`, and `relation2id_2`; optional `relation2id_common` declares shared relation IDs. Entity IDs must be nonnegative, disjoint across KGs, and ordered with KG1 IDs before KG2 IDs. Relation IDs must be disjoint except for explicitly declared shared relations. Use contiguous IDs for efficient storage. Triple arrays have integer columns `[head, relation, tail]`, and alignment arrays have integer columns `[KG1_entity, KG2_entity]`. Splits must be disjoint and nonempty. Supply original triples; inverse edges are added by the loader. Only fold 1 is used.

The two pretraining datasets and 29 evaluation datasets are listed in [paper_protocol.py](src_R2MP/paper_protocol.py). This repository contains source code and synthetic tests; benchmark data and trained checkpoints are not bundled.

## Training, evaluation, and fine-tuning

Run commands from the repository root. Choose the GPU explicitly (`--gpu 0` for a single-GPU machine); the CLI default is GPU 1. `--cpu` selects CPU execution.

```bash
# Pretrain the full model (100 epochs by default).
python src_R2MP/run.py train --seed 1234 --gpu 0

# Evaluate a saved model on all 29 datasets, or specify a subset.
python src_R2MP/run.py evaluate --checkpoint /path/to/checkpoint --gpu 0
python src_R2MP/run.py evaluate --checkpoint /path/to/checkpoint --datasets 'OpenEA#D_W_15K_V1' --gpu 0

# Fine-tune one target dataset from the shared seed-1234 pretrained model.
python src_R2MP/run.py finetune --checkpoint /path/to/seed1234/checkpoint --datasets 'Others#ZH_EN' --seed 2028 --gpu 0
```

`--checkpoint` takes a directory containing `model_best.tar`. Fine-tuning starts a new optimizer and defaults to 5 epochs, at most 1,000 batches per epoch. Run targets independently from the same pretrained checkpoint. `train --checkpoint` initializes weights; it does not resume optimizer or scheduler state.

Each invocation writes a separate directory under `results/r2mp_clean/` with its configuration, log, completion record, and applicable checkpoint/metrics files. `effective_config.json` records batch sizes after OOM reductions. Set `--output` to change the output root.

## Ablations and sensitivity analyses

| `--variant` | Setting |
|---|---|
| `full` | Full R2MP |
| `no_role_initialization` | w/o role-guided initialization |
| `no_role_pair_channels` | w/o role-pair channels |
| `random_groups` | w/ random grouping |

Use the same variant when training and evaluating its checkpoint. `--alpha` controls role granularity. `--anchor-sensitivity --anchor-ratio 0.5` retains half of the training anchors for the anchor-availability analysis; include `--anchor-sensitivity` for its ratio-1 control as well.

Training and validation relation graphs use training alignments only. Standard test relation graphs include training and validation alignments. Role-pair channels are built from training alignments, and each training query's direct alignment edges are masked. Anchor-sensitivity evaluation uses training alignments only. Evaluation scores KG1-to-KG2 pairs and samples at most 10,000 test pairs per dataset. `--strict-deterministic` enables deterministic PyTorch operations.

## Checks and reproducibility

```bash
python -m unittest discover -s tests -v
```

The CPU tests cover all four variants, validation graph isolation, inference without gold target IDs, isolated entities, invalid arguments, high-degree relation graphs, and OOM retries without repeated optimizer updates. They are small functional checks, not a rerun of the full benchmark.

Historical checkpoints are accepted after filtering known unused parameter keys. Removing those parameters changes the random initialization sequence for fresh training. The release also uses 64-bit relation co-occurrence counts to prevent overflow in graph construction; outputs on affected graphs can therefore differ from older code even with the same checkpoint. Historical results have not been replaced by a full rerun of this release.

## Citation

If you use R2MP in your research, please cite our paper:

```bibtex
@inproceedings{cui2027r2mp,
  title     = {{SameAs} Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models},
  author    = {Cui, Yuanning and Sun, Zequn and Hu, Wei and Xin, Kexuan and Xie, Yanchun and Chen, Ziniu and Li, Ming and Fu, Daoyong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The existing GPL-3.0 license is preserved; see [LICENSE](LICENSE).
