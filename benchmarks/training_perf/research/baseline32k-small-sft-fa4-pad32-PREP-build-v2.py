"""Append-only2GiB cache budget; actual closed emptycache audit retained."""
import argparse
import ast
import copy
from pathlib import Path
worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v2')
controller=__import__('baseline32k-small-sft-fa4-pad32-controller-v2')
HERE=worker.HERE;PROOF=HERE/(worker.PREFIX+'CPUproof-v2.json')
def sources():
    pending=[worker.ENTRY,Path(controller.__file__).resolve(),Path(__file__).resolve(),HERE/(worker.PREFIX+'CPUproof-v2.py')];seen=set()
    while pending:
        path=pending.pop()
        if path in seen:continue
        seen.add(path)
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__import__' and n.args:
                name=n.args[0]
                if isinstance(name,ast.Constant) and isinstance(name.value,str):
                    target=HERE/(name.value+'.py')
                    if target.is_file():pending.append(target.resolve())
    return {str(p):worker.sha(p) for p in seen}
def build():
    plan=copy.deepcopy(worker.read(worker.base.PREP));audit=HERE/'baseline32k-small-sft-fa4-pad32-cache-audit-v1.json'
    plan.update(schema='current32K_local_FA4_future_pad32_PREP_v2',job_label='baseline32k-small-SFT-FA4-future-pad32-SM120-v2',
        cost=worker.operation.LIMITS,compiler_cache_reserve_bytes=2*2**30,
        resource_revision=dict(cache_cap_bytes=2*2**30,enforcement='Actual parent100ms sampled directory-byte gate; overshoot possible',
            original_v1_preserved=True,all_other_budgets_and_math_unchanged=True,closed_cache_audit=dict(path=str(audit),sha256=worker.sha(audit))))
    plan['source_sha256'].update(sources());plan['source_sha256'][str(audit)]=worker.sha(audit)
    return plan
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
