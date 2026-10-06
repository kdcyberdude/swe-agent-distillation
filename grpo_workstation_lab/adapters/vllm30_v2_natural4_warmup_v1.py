"""Exact internal vLLM 0.30 sampler warmup guard for the V5 overlay.

The source pins in activation_v5 bind warmup.py and sampling_params.py. Only
the observed single, two-token sampler warmup is admitted by this exception.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


WARMUP_ID = "_warmup_0_"
WARMUP_SOURCE_SHA256 = "423ac32d58fe008c228cfa223e4fcebfcf87e3463a9dbdf80a083c0578d73723"
SAMPLING_SOURCE_SHA256 = "f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea"


def check_sources(root: Path) -> None:
    for name, expected in (
        ("vllm/v1/worker/gpu/warmup.py", WARMUP_SOURCE_SHA256),
        ("vllm/sampling_params.py", SAMPLING_SOURCE_SHA256),
    ):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"V5 internal warmup source pin differs: {name}")


def _is_exact_params(params: object) -> bool:
    cls = type(params)
    if cls.__module__ != "vllm.sampling_params" or cls.__name__ != "SamplingParams":
        return False
    return params == cls.for_sampler_warmup()


def classify_request(request: object) -> bool:
    """Return true only for exact internal warmup; reject near matches.

    A normal external request returns false and still enters the unchanged
    actor capture path. The V5 overlay is deliberately limited to one warmup
    request; a different vLLM warmup shape needs fresh source review.
    """
    req_id = getattr(request, "req_id", None)
    params = getattr(request, "sampling_params", None)
    looks_like_warmup = isinstance(req_id, str) and req_id.startswith("_warmup")
    warmup_params = _is_exact_params(params) if params is not None else False
    if not looks_like_warmup and not warmup_params:
        return False
    if (req_id != WARMUP_ID or not warmup_params or
            getattr(request, "prompt_token_ids", None) != [0, 1] or
            getattr(request, "prefill_token_ids", None) != [0, 1] or
            getattr(request, "num_computed_tokens", None) != 0 or
            getattr(request, "mm_features", None) != [] or
            getattr(request, "pooling_params", None) is not None or
            getattr(request, "lora_request", None) is not None):
        raise ValueError("unrecognized or modified internal warmup request")
    return True


def require_known_warmup_id(req_id: str, registered: set[str]) -> bool:
    if req_id == WARMUP_ID:
        if req_id not in registered:
            raise ValueError("internal warmup ID was not registered")
        return True
    if req_id.startswith("_warmup"):
        raise ValueError("unrecognized internal warmup ID")
    return False
