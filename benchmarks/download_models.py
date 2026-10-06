"""Resume public Hugging Face model downloads without account credentials."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

from huggingface_hub import snapshot_download  # noqa: E402
import httpx  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gemma-4-31b-it": ("google/gemma-4-31b-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "muse-glimmer-30b": ("meta-models/Muse-Glimmer-30B", "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"),
    "agentic-27b": ("opencsg/Agentic-27B", "2173ae2effcf4237ac75bb802ad150fba2e447f2"),
    "orcasaq-2-27b": ("orcarouter/OrcaSAQ-2-27B", "15d20d7e9ae4fd89d1a47878f69381760169445b"),
}


def download(name: str, workers: int) -> str:
    repository, revision = MODELS[name]
    path = ROOT / "models" / name
    attempts = 0
    while True:
        try:
            snapshot_download(repository, revision=revision, local_dir=path,
                              token=False, max_workers=workers)
            return f"{name}: {path}"
        except httpx.TransportError as exc:
            attempts += 1
            delay = min(30 * attempts, 300)
            print(f"{name}: transport interrupted ({type(exc).__name__}); retrying in {delay}s", flush=True)
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", choices=MODELS)
    parser.add_argument("--missing-only", action="store_true", help="Resume only incomplete model snapshots")
    parser.add_argument("--parallel-downloads", type=int, default=2)
    parser.add_argument("--workers-per-model", type=int, default=4)
    args = parser.parse_args()
    models = args.models or list(MODELS)
    if args.missing_only:
        from continue_runs import downloaded

        models = [name for name in models if not downloaded(name)]
    if not models:
        print("All requested model snapshots are complete", flush=True)
        return
    with ThreadPoolExecutor(max_workers=args.parallel_downloads) as pool:
        futures = [pool.submit(download, name, args.workers_per_model) for name in models]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
