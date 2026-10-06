# Adapter reload memory candidate

The full 3-rank 32k export v2 completed the optimizer step and wrote the
168 MB adapter plus manifest. All ranks then failed during the first four-token
`verify_adapter_reload()` forward; rank 0's traceback reaches the flex-attention
CUDA kernel launch with `CUDA driver error: out of memory`.

The probe keeps `hidden`, `new`, and `loss` from the 32k step alive through
export. It also keeps optimizer gradients. Rank 0 reported a 25.750 GiB
backward allocation peak and 28.824 GiB reservation peak on a 31.36 GiB GPU.
The candidate deletes the step-only references after their metrics are
recorded. Before verification, both probe and train-step clear gradients,
run garbage collection, trim the CUDA allocator cache, and log per-rank
allocated, reserved, and device-free GiB plus the collective minimum free
space. A collective 1 GiB guard fails cleanly if cleanup still leaves too
little headroom. Gradient values, clipping, optimizer state, and adapter
contents are determined before this cleanup.

Patch base trainer SHA:
`afce0b835637a58d20bc2d41e83edaa0c19553a4af6431499ccb74d13aee545c`.
`git apply --check` and syntax compilation passed. The existing CPU trainer
suite passed 19 tests (one skipped). GPU memory reduction and the full-model
reload remain unverified; this is an unapplied patch.
