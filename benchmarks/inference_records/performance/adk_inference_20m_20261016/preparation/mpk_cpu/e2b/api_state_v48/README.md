# Native API state control after the reproducing V45 prefix

V45 independently closes original335, six useful334/445 native snapshots and
621 registered tensors. A fresh CPU comparison additionally verifies that all
nine original B6-plus-three-B1 prompts, tokens, text and finish reasons match
the retained24-response control exactly. This clears the previous missing
native-prefix prerequisite for this state probe; old failed audits stay retained.

The controller preserves the earlier API state probe. Only its native source
manifest reader adapts to V45's absolute-path format, and an ownership label
allows bounded cleanup of its own container. The API requests remain the exact
six originals, including per-request seed42. Engine42, compiled native BF16,
APCoff, .8 memory, DP6/TP1/PP1, routing, original cache2525, caps and sampling
remain unchanged. No precision, policy, reference or correctness waiver.

Require all six original API outputs, including the known wrong case85, before
exporting read-only GPU1 model/settings/input state. A changed or partial control
exports no state. This is diagnostic native work, not Mirage, ADK actor work,
full-corpus qualification or a ten-minute performance result. The separate
Mirage numerical-policy question remains pending and its gates stay unchanged.

Bound: six original responses, physical0-5 exclusive, GPU6 excluded; queue22CPU/
195GiB/700s, serving16CPU/64GiB. Parent watchdog620s plus labelled owned-container
cleanup. No automatic GPU successor. Preserve all requests/replies/failures and
metadata; no tensor weights are exported.

```sh
env CUDA_VISIBLE_DEVICES= PYTHONPATH=benchmarks/training_perf PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/mpk_staging/e2b/api_state_v48/test_controller.py
```
