# Original V6 policy handoff: p2 through p6

CPU preparation only. ROOT owns all runtime actions. The real p2 export was not available while this packet was staged; the command plan explicitly retains two required actual input variables. No p2 qualification or resume is claimed.

Use `orchestration/root_qualify_actual_PP1_pool_v3.py`. Set the following variables from the genuine immutable published export; the unchanged V3 export reader checks actual adapter bytes, the exact original V6 contract/source map and all six optimizer/RNG file hashes before rendering commands.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages \
/usr/bin/python3 grpo_workstation_lab/orchestration/root_qualify_actual_PP1_pool_v3.py \
  --actors RESUMHEADPP1P2A RESUMHEADPP1P2B RESUMHEADPP1P2C \
  --frozen RESUMFROZENP3 \
  --adapter "$actual_p2_export_directory" \
  --policy-version native-p2 --policy-alias gemma4-resum-native-p2 \
  --policy-checkpoint "$actual_p2_adapter_tensor_sha256" \
  --seed-base 2026100560 \
  --output grpo_workstation_lab/orchestration/native_p2_actual_qualified_PP1_pool_v1.json
```

Without `--execute`, this checks the actual export and prints all four exact restart argv arrays; it performs no HTTP or service actions. ROOT executes those existing actor V4/frozen V3 parents after exact previous-owner/lease/TMP reconciliation and their original resource gates. Add `--execute` to the same helper invocation only after the new actual owners are ready: it runs three ordinary warm requests concurrently, retains the original native/current and selected adapter-byte verifier, and creates the original schema3 bundle with assignment `[0,1,2,0,1,2]`.

The four services retain ports8050/8051/8052/8040, 12000seconds each, 48GiB and8CPU each, maxseq1/combined32768, acting GPU0/1/5 with2GiB reserve and frozen PP3 GPU2/3/4 with1GiB reserve. Original parent-declared worker argv remain unchanged. ROOT control processes use `/usr/bin/python3` and the explicit environment above because its stdlib provides `os.pidfd_open` for failed-launch cleanup. Original current-boot capacity/highwater/model receipts and actual source reviews are reused.

For original V6 p3 through p6, supply the actual export/version/alias/checkpoint, three fresh owner IDs and actual frozen ID, a fresh output path and prescribed warm seed base. This reader intentionally rejects a new profile source map until an explicit reviewed reader successor exists. Zero-variance iterations do not invent a new policy or export.

Sealed files:

- `reports/root_qualify_actual_PP1_pool_v3_CPU_candidate.json`: `eef01f8f405815b55598e968e1d999ea36409e3b44f43ab102f029a308b76c19`,394pins; preserves the old390candidate and its five checks.
- `reports/root_actual_PP1_p2_restart_and_qualification_plan_v2.json`: `d46c499f3ba442d76990a8df4c6bbbd602e91105bcf7ca0a0c0f493bd79b9c5f`.
- V3 helper source: `ff03adc6e39a83f8d49152a0772a9201ff881c14dedd8b2e0c5b59c0b21711be`.

Two focused command correction checks passed in1.024seconds under the required system Python environment; actual `os.pidfd_open` availability and uninitialized CUDA were checked. The five V2 focused checks passed in5.787seconds. An initial fixture missing `time.monotonic` is preserved separately; only the test fixture changed to resolve it. No independent review, actual p2 runtime qualification or speed result is claimed by this CPU packet.
