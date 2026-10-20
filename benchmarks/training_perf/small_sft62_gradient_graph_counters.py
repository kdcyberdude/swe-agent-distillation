"""Original full counters and explicit600-average goal for exact validation graphs."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import small_sft62_gradient_batch_counters as original

HERE=Path(__file__).resolve().parent


def validation_proofs(output,updates):
    proofs=[]
    for rank in range(6):
        proof=json.loads((Path(output)/f'rank{rank}.gradient-graph.json').read_text())
        if not proof['passed'] or proof['calls']!=updates+1 or proof['audits']!=2 or proof['audited_gradients']!=100:
            raise ValueError('Actual warmup/update2 exact100gradient audits and every validation call required')
        proofs.append(proof)
    return proofs


def configure(*,build,extension):
    factory=FunctionType(original.configure.__code__,
        {**original.configure.__globals__,'validation_proofs':validation_proofs})
    controller=factory(build=build,extension=extension)
    controller.__globals__['_WORKER']=HERE/'small_sft62_gradient_graph_observed_worker.py'
    return controller


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True);p.add_argument('--screen-updates',type=int,choices=(2,))
    a=p.parse_args();permission=original.original.capability();original.original.validate_extension(a.extension)
    proof=json.loads((a.build/'result.json').read_text());binary=a.build/'small_sft50_pm_collector'
    if not proof['passed'] or hashlib.sha256(binary.read_bytes()).hexdigest()!=proof['binary_sha256']:
        raise ValueError('Original unchanged10ms collector CPU proof required')
    configure(build=a.build,extension=a.extension)(a.output,'optimized',attention_cache=True,
        fine_observer=True,snapshot_update17=a.screen_updates is None,screen_updates=a.screen_updates)
    (a.output/'capability.json').write_text(json.dumps(permission,indent=2)+'\n')
