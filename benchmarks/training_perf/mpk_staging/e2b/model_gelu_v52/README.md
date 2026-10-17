# Verified GELU in the complete E2B graph

V52 connects V51's real-input-qualified mode10 GELU product to all35 MLP layers
of the original909-node graph. The15 ordinary layers use6144 outputs and20
shared-KV layers use12288. The model input names, weights, other operations,
attention owners/windows, represented scalar operations and stopping policy
remain those of V18. Earlier versions stay sealed.

Mode10 retains FP32 through the up multiplication and rounds only its output.
The graph now describes that boundary correctly. The runtime is the unchanged
sealed `compiled_gelu_runtime_v33`, whose actual builder removes fast math when
mode10 is registered. V51 independently verifies two actual native inputs;
neither that evidence nor CPU compilation establishes full-model correctness.

```sh
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/model_gelu_v52 -p 'test_*.py' -v
```

CPU code generation binds shapes from V45's actual621-tensor native state,
not model weights. Its generated initialization contains symbolic storage and
must never be executed as inference. A GPU worker must attach live native
weights and imported cache values through the actual integration factory.
Native cache export/import, full-step logits/token checks, resident token-loop
execution, serving qualification and matched600-second measurements remain.
