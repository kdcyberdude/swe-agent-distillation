"""Fresh current-only cold17 costs; reuse unchanged native controls and arithmetic quality."""
import argparse
import inspect
import os
from pathlib import Path
import shutil
import signal
import time

import small_sft62_pair as original
from small_sft62_gradient_batch_counters import validation_proofs
from small_sft62_sustained_worker import replace_exact

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent/'results/training_perf/gpu_queue/jobs/small-sft62-all-device-RMS-matched17-two-seed-20261019-v1/worker'
IDENTITY = ('model','model_config_sha256','checkpoint_header_sha256','checkpoint_bytes',
    'huggingface_revision','precision','torch','transformers','uuids','world_size',
    'assignment','example_order','inputs_sha256','lora_rank','lora_alpha')


def train_source():
    return replace_exact(inspect.getsource(original.train),[
        ("str(HERE/'small_sft62_pair_worker.py')",
         "str(HERE/'small_sft62_gradient_batch_aux_worker.py'), '--task', 'pair'")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=list(original.UUIDS):
        raise ValueError('Exact queue-owned GPUs0–5 required')
    cores = sorted(os.sched_getaffinity(0))
    if len(cores)!=26:raise ValueError('Original24trainer/two measurement CPU cores required')
    descriptors = tuple(original.leases.inherited_leases(original.leases.LAB,list(original.UUIDS)).values())
    output = a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(output).free<4*2**30:raise ValueError('FourGiB output reserve required')
    os.sched_setaffinity(0,cores[24:])
    def interrupted(number,frame):raise InterruptedError('Bounded cold17 signal '+str(number))
    for number in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM):signal.signal(number,interrupted)
    signal.alarm(500);deadline=time.monotonic()+480
    original.write(output/'cost.json',dict(decision='Whole cold17 time/energy for the validation transfer schedule, both original seeds, using retained unchanged native controls.',
        cheaper_evidence='Exact gradient identity establishes unchanged arithmetic and lets original heldout pilots apply; steady-state600 does not establish cold launch/compilation/state handoff costs.',
        original_control=str(CONTROL),controller_seconds=500,queue_seconds=550,
        CPU_threads=26,host_RAM_GiB=128,seeds=[7,11],GPU6_excluded=True,
        model_binary_disk_exports=0,RAM_state_tensors=400,output_limit_GiB=4,
        quality_scope='Reuse original all-six RMS arithmetic and matched17 heldout pilots by exact validation operation/byte/norm/snapshot identity. No fresh convergence or repair claim.'))
    scope=dict(original.train.__globals__)
    exec(compile(train_source(),__file__+':train','exec'),scope);train=scope['train']
    report=dict(passed=False,seeds=[],quality_evidence=str(CONTROL/'result.json'))
    sampler=original.Sampler(output/'board-energy.jsonl',list(original.UUIDS))
    try:
        time.sleep(.25)
        quality=original.read(CONTROL/'result.json')
        if not quality['passed']:raise ValueError('Original arithmetic quality evidence required')
        for seed in (7,11):
            held=None
            try:
                case,held=train('current',seed,output/f'current-seed{seed}',a.extension,cores[:24],descriptors,deadline)
                time.sleep(.25)
                case['board_energy']=original.energy_readout(output/'board-energy.jsonl',list(original.UUIDS),case['start_ns'],end_ns=case['end_ns'])['windows'][0]
                original.write(output/f'current-seed{seed}.cost.json',case)
                before=original.read(CONTROL/f'native-seed{seed}/result.json')
                after=original.read(Path(case['result_path']))
                if any(before[k]!=after[k] for k in IDENTITY):raise ValueError('Retained native control model/runtime/documents/objective mismatch')
                proofs=validation_proofs(Path(case['result_path']).parent,17)
                control=original.read(CONTROL/f'native-seed{seed}.cost.json')
                row=dict(seed=seed,current_cost_path=str(output/f'current-seed{seed}.cost.json'),
                    reused_native_cost_path=str(CONTROL/f'native-seed{seed}.cost.json'),
                    current_seconds=case['seconds'],native_seconds=control['seconds'],
                    wholejob_speedup=control['seconds']/case['seconds'],
                    board_energy_reduction_lower_fraction=1-case['board_energy']['joules_upper']/control['board_energy']['joules_lower'],
                    original_heldout_upper95_delta_NLL=next(v['upper95_delta_NLL'] for v in quality['seeds'] if v['seed']==seed),
                    validation_proofs=proofs,finite_replica_state_tensors=400,model_binary_disk_exports=0)
                report['seeds'].append(row);original.write(output/'result.json',report)
                if row['wholejob_speedup']<=1 or row['board_energy_reduction_lower_fraction']<=0:
                    raise ValueError('New cold17 scheduling costs must improve on retained matched native costs')
            finally:
                if held is not None:os.close(held)
        report.update(passed=True,scope='Fresh empty-cache current cold17 process time and six-board energy through actual sealed-RAM state handoff, compared with retained unchanged model/runtime native controls. Arithmetic/quality evidence reused by exact validation equivalence; no new heldout/convergence claim.')
        original.write(output/'result.json',report)
    finally:
        sampler.close();signal.alarm(0)


if __name__=='__main__':main()
