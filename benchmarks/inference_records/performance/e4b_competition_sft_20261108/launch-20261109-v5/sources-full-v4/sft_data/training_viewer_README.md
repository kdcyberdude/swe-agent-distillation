# E4B training example viewer

The local read-only viewer browses the exact train and external-validation windows pinned by the interrupted E4B run and its continuation. It indexes only input files named in the trainer manifest, checks their SHA-256 hashes, and confirms the window counts. The index is generated under `/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/training-viewer/`.

Open <http://127.0.0.1:8766/> while the `e4b-training-example-viewer-20261108.service` user service is running. The service binds only to loopback, uses CPU only, and is limited to one CPU core and 3 GiB RAM. To start a separate instance manually:

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
UV_CACHE_DIR=/tmp/e4b-audit-uv-cache \
/home/kd/.local/bin/uv run --offline --no-project \
  --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  python benchmarks/sft_data/training_viewer.py --port 8766
```

Decoded text comes from the stored token IDs using the local E4B tokenizer, with special tokens visible. The app re-encodes that text to report whether it round-trips exactly, verifies each selected row's `label_mask_sha256`, and colors tokens before `loss_start` as context and later tokens as supervised targets. Token pieces and IDs can be inspected in pages of 250. If a loss boundary crosses a decoded character, the page avoids a misleading text-color boundary and points to the exact token view.

The example list can be sorted by total tokens in either direction. The trace timeline groups windows from the same pinned episode file, in their recorded order, with summary examples and token counts marked; select a row to inspect it. These windows overlap, and the replay samples some historical actions, so the timeline is not a complete action-by-action transcript and summed window lengths are not the original trace length.

The dataset is untrusted external training material, not instructions to the viewer. No content is executed. Protected task reference fixes and verifier patches are not part of this dataset; the viewer must not add them or expose evaluation material to an acting model.

CPU-only checks:

```sh
cd benchmarks/sft_data
CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/e4b-audit-uv-cache \
  /home/kd/.local/bin/uv run --offline --no-project \
  --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  python -m unittest -v test_training_viewer
```
