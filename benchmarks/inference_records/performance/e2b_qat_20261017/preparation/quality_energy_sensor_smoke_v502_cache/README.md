# Real counter API smoke passes

The complete observer passes four actual native NVML counter snapshots on
exactly GPUs 0–5 around a bounded CPU-only SHA256 child. CUDA visibility is
empty; no Torch/model import, CUDA allocation, GPU workload or GPU lease is
created. All six reported counters are finite, nonnegative and nondecreasing;
the normal complete-child report is retained with its raw samples and sources.

This complements the seven mocked CPU tests for mathematical bounds and
failure handling. It verifies actual API availability and data format, not
physical sensor accuracy or equivalent-quality evaluation energy. Existing
board activity is included. No inference generation or quality qualification
was performed. Original runtime copies remain on Alex.
