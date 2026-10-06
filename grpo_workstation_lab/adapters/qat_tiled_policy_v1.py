"""Opt-in meta policy construction; no QAT weight load or GPU admission."""

from pathlib import Path
import sys


def make_tiled_policy(base):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import resum_training as resum
    from gemma_tiled_efficient_training_v1 import register_training_backend

    policy = resum.make_policy(base, rank=32, alpha=64, attention_backend="sdpa")
    policy.config._attn_implementation = register_training_backend()
    return policy
