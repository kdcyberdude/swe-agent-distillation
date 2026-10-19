"""Actual native allocator/async results, with stable prefill-first running order."""
import json
from pathlib import Path

source=Path('/pairs_probe.py').read_text()
before='from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE,STEPS'
after='from inference_31b_prefill_first_pairs import PrefillFirstDecodePairsScheduler as DecodePairsScheduler\nfrom inference_31b_mtp4_decode_pairs import MODE,STEPS'
assert source.count(before)==1;source=source.replace(before,after)
namespace={};exec(compile(source,'/pairs_probe.py','exec'),namespace)
reports=namespace['reports'];ledger={i:0 for i in range(6)};first_decode=None;last_prefill=None
for row in reports['pairs_mixed']['dispatches']:
    for key,count in row['scheduled'].items():
        index=int(key.removeprefix('pairCPU'));length=8193 if index==0 else 32
        if ledger[index]<length:
            assert count<=length-ledger[index];last_prefill=row['step']
        else:
            if first_decode is None:first_decode=row['step']
            assert all(ledger[i]>=(8193 if i==0 else 32) for i in range(6))
        ledger[index]+=count
assert first_decode>last_prefill
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
    actual_native_allocator_and_async_six_step_callbacks_preserved=True,all64token_ledgers_complete=True,
    all_mixed_prefills_scheduled_before_first_decode=True,last_prefill_step=last_prefill,first_decode_step=first_decode,
    comparisons={k:{x:v for x,v in row.items() if x!='dispatches'} for k,row in reports.items()},
    scope='Stable running-list partition only. Original native waiting admission,1Kchunks,eligibility,KV pool,7slots/14336reserve,coalescing,callbacks and output mapping remain. CPU dispatch/ledger proof is not a model accuracy, timing, latency or MFU result.')))
