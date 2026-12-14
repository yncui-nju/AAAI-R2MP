import os
import random
import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False):
    """Seed all RNGs, optionally enabling strict reproducible CUDA execution."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def cal_ranks(scores: torch.Tensor, objs: torch.Tensor):
    """
    Return 1-based ranks for the gold object ids in each score row.

    Args:
        scores: Tensor with shape (batch_size, entity_num).
        objs: Tensor with shape (batch_size,) containing target entity ids.
    """
    sorted_indices = torch.argsort(scores, dim=1, descending=True)
    ranks = (sorted_indices == objs.unsqueeze(1)).nonzero()[:, 1]
    return ranks + 1


def cal_performance(ranks):
    """Calculate MRR and Hits@K from a rank array."""
    mrr = (1.0 / ranks).sum() / len(ranks)
    h_1 = sum(ranks <= 1) * 1.0 / len(ranks)
    h_3 = sum(ranks <= 3) * 1.0 / len(ranks)
    h_5 = sum(ranks <= 5) * 1.0 / len(ranks)
    h_10 = sum(ranks <= 10) * 1.0 / len(ranks)
    return (mrr, h_1, h_3, h_5, h_10)
