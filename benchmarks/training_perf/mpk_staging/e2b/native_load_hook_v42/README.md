# Native load-hook controls

V40's automatic and empty-subclass workers both reproduce original335. V41's
unchanged V37 observer in the state-controller flow reproduces all nine V37/V39
responses, including377, and stops before tensor export. All failures remain
binding. No Mirage operation has run in these controls.

This pair retains V40's state-controller bytes, including its original history,
sampling, explicit subclass and post-response state RPC. First the subclass only
forwards `load_model` to the native superclass with the same false dummy-weight
argument. Only after original335 passes does the second process add V39's
post-load `PyCodeCache` import and bound-method retention. It changes no loader,
kernel, compiled wrapper, tensor allocation or pre-request RPC. The actual image
source has no decorator around native `Worker.load_model`. A CPU import probe
finds no change to the recorded Torch precision/default/grad settings; GPU
behavior still requires this bounded control. No causal conclusion is assumed.

At most18 native responses, two fresh sequential instances, GPU1 only,
Docker8CPU/32GiB/270s phases, queue10CPU/40GiB/700s. Stop before the second model
if the first original335 check fails. No automatic GPU successor. Matching target
hashes remain diagnostic; other prefix responses and full quality are unqualified.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_load_hook_v42 -p 'test_*.py' -v
```
