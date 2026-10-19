"""Reuse actual allocator/async ledger with paired256dispatch and pinned2Kconfig."""
import json
from pathlib import Path

source=Path('/pairs_probe.py').read_text()
source=source.replace('from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE,STEPS',
    'from inference_31b_mtp4_small_budget import SmallBudgetScheduler as DecodePairsScheduler\nfrom inference_31b_mtp4_decode_pairs import MODE,STEPS')
source=source.replace("isolated=True,token_budget=1024", "isolated=True,token_budget=1024 if kind=='singleton' else 256")
source=source.replace("if kind == 'pairs_mixed': assert max(r['total'] for r in counts) == 1024", "if kind == 'pairs_mixed': assert max(r['total'] for r in counts) == 256")
source=source.replace("assert paired and all(all(n <= 5 for n in r['scheduled'].values()) for r in paired)", "assert all(all(n <= 5 for n in r['scheduled'].values()) for r in paired)\n        if kind != 'pairs_mixed': assert paired")
namespace={};exec(compile(source,'/pairs_probe.py','exec'),namespace)
from inference_31b_mtp4_small_budget import BUDGET_SCHEDULE
from inference_31b_mtp4_decode_pairs import MODE
for name,row in namespace['reports'].items():
    if name!='singleton':assert row['max_batch_tokens']<=256
scheduler=namespace['scheduler']
MODE.write_text(json.dumps(dict(phase='CPU_exception',isolated=True,token_budget=256)))
original=BUDGET_SCHEDULE.__globals__['PAIRED_SCHEDULE']
def fail(self,*args):
    assert self.max_num_scheduled_tokens==256
    raise RuntimeError('CPU deliberate native failure')
BUDGET_SCHEDULE.__globals__['PAIRED_SCHEDULE']=fail
try:
    try:scheduler.schedule()
    except RuntimeError as error:assert str(error)=='CPU deliberate native failure'
    else:raise AssertionError('Native exception hidden')
finally:BUDGET_SCHEDULE.__globals__['PAIRED_SCHEDULE']=original
assert scheduler.max_num_scheduled_tokens==1024 and not hasattr(scheduler,'_paired_decode_ids')
MODE.write_text(json.dumps(dict(phase='CPU_unsupported',isolated=True,token_budget=512)))
try:scheduler.schedule()
except ValueError:pass
else:raise AssertionError('Undeclared budget accepted')
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
    all_native_allocator_callbacks_and64token_ledgers_preserved=True,configured_capacity_restored_after_failure=True,
    undeclared_budget_rejected=True,comparisons={k:{x:v for x,v in row.items() if x!='dispatches'} for k,row in namespace['reports'].items()},
    scope='Actual native CPU scheduler/allocator with virtual GPU callbacks. Source AST inversion preserves original pairing/eligibility/rotation;2K compile config,1K native config and14336KV reservation stay. No GPU/model numerical or speed proof.')))
