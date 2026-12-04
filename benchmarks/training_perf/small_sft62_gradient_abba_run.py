"""One32update balanced native-hash on/off diagnostic, with all original model guards."""
import argparse
import ast
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS
import small_sft62_gradient_abba as policy
import small_sft62_gradient_sampling_bracket as baseline

HERE=Path(__file__).resolve().parent


def statistics(intervals):
    import numpy as np
    differences=[];controls=[];candidates=[]
    for block in range(7):
        steps=range(5+4*block,9+4*block)
        ref=[intervals[i] for i in steps if policy.sampled(i)]
        cand=[intervals[i] for i in steps if not policy.sampled(i)]
        controls.extend(ref);candidates.extend(cand);differences.append(sum(ref)/2-sum(cand)/2)
    values=np.array(differences);mean=float(values.mean())
    null=[sum(s*v for s,v in zip(signs,differences))/7 for signs in itertools.product((-1,1),repeat=7)]
    probability=sum(v>=mean-1e-15 for v in null)/len(null)
    lower=float(np.quantile(values[np.random.default_rng(180).integers(0,7,size=(10000,7))].mean(axis=1),.05))
    return dict(block_savings_seconds=differences,mean_saving_seconds=mean,
        lower95_block_bootstrap_saving_seconds=lower,one_sided_exact_sign_randomization_p=probability,
        mean_native_hash_interval_seconds=sum(controls)/14,mean_unhashed_interval_seconds=sum(candidates)/14,
        performance_gate_passed=mean>.005 and lower>0 and probability<=.05 and sum(candidates)/14<3.7165886084630055)


def inspect_model(output):
    # Reuse the exact all-six RMS cache/work/state/MLP/attention/memory inspector.
    tree=ast.parse(baseline.source())
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('USEFUL','TOKENS') for t in n.targets)
        or isinstance(n,ast.FunctionDef) and n.name in ('read','inspect_model')]
    scope=dict(json=json,math=math,UPDATES=32)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),__file__+':original-inspector','exec'),scope)
    return scope['inspect_model'](output,fused=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compressible-extension',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=list(UUIDS):raise ValueError('Exact queue-owned GPUs0–5 required')
    output=a.output;output.mkdir(parents=True,exist_ok=False)
    (output/'cost.json').write_text(json.dumps(dict(decision='Within-process balanced diagnostic SHA256 effect after three independent-context brackets failed; no promotion of those failures.',
        reason='Validation-local wins accompanied by8-20ms backward shifts across separate workers. One trajectory keeps allocator/import/thermal history shared, randomized balanced blocks cancel linear time trends;600fullcountercontinuous candidate still decides qualification.',
        updates=32,preconditioning_updates=4,blocks=7,block_assignment_seed=180,pattern=policy.PATTERN,
        gate='Mean saving>5ms AND one-sided10000block-bootstrap lower95>0 AND exact2^7sign-randomizationp<=.05 ANDcandidateinterval<3.71658861s. Original all-step checks/32realupdates/400states/memory/cache/work guards required. Fixed before data.',
        measurement='Rank0 monotonic update start-to-next-start, finalstop after final energy query; includes all inter-update checks/barriers. Whole-span must agree within0.1s with original measured_loop.',
        queue_seconds=260,trainer_seconds=210,CPU_threads=26,host_RAM_GiB=128,GPUs=list(range(6)),GPU6_excluded=True,model_binaries_written=0),indent=2)+'\n')
    folder=output/'candidate'
    command=[str(HERE.parents[1]/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        str(HERE/'small_sft62_gradient_abba_model.py'),'--output',str(folder),'--candidate','optimized',
        '--attention-cache','--resident-cache','--repeats','32','--compressible-extension',str(a.compressible_extension),'--residual-rms']
    with (output/'candidate.stdout').open('x') as stdout,(output/'candidate.stderr').open('x') as stderr:
        launched=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=210,cwd=HERE.parents[1],
            env=dict(os.environ,PYTHONPATH=str(HERE)+os.pathsep+str(HERE.parents[1])))
    if launched.returncode:raise RuntimeError('One balanced diagnostic trainer failed')
    model=inspect_model(folder)
    result=json.loads((folder/'result.json').read_text())
    rank_rows=[]
    for rank in range(6):
        rows=json.loads((folder/f'rank{rank}.json').read_text())['rows'];rank_rows.append(rows)
        proof=json.loads((folder/f'rank{rank}.gradient-ABBA.json').read_text())
        expected=[i for i in range(33) if policy.sampled(i)]
        if not proof['passed'] or proof['calls']!=33 or proof['audited_gradients']!=100 or proof['logged_repetitions']!=expected or proof['unhashed_calls']!=14:
            raise ValueError('All original training checks and balanced hash/null calls required')
        for i,row in enumerate(rows):
            value=row['gradient_sha256']
            if not (isinstance(value,str) and len(value)==64 if policy.sampled(i) else value is None):raise ValueError('Exact diagnostic hash/null policy required')
    rows=rank_rows[0]
    intervals={i:((rows[i+1]['_abba_start_ns'] if i<32 else rows[32]['_abba_stop_ns'])-rows[i]['_abba_start_ns'])/1e9 for i in range(1,33)}
    span=(rows[32]['_abba_stop_ns']-rows[1]['_abba_start_ns'])/1e9
    if min(intervals.values())<=0 or abs(span-result['measured_loop']['seconds'])>=.1:raise ValueError('Original complete-loop monotonic interval accounting required')
    report=dict(passed=True,**statistics(intervals),intervals_seconds=intervals,complete32_span_seconds=span,
        original_measured_loop_seconds=result['measured_loop']['seconds'],model=model,pattern=policy.PATTERN,
        scope='One unchanged training trajectory: balanced diagnostic hash on/off intervals, same original every-step checks/Adam. First4updates excluded only from paired effect estimate, all32realupdates retained. Statistical screen alone gives no600MFU/quality claim. Production successor uses ordinary0/1/2/every64diagnostic sampling, originalfullcounters andcontinuous600goal remain mandatory.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
