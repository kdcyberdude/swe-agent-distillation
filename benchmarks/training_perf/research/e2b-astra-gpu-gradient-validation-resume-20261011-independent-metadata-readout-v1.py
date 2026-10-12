"""Independent actual48 metadata closure; never substitutes for root archive admission."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='e2b-astra-gpu-gradient-validation-resume-20261011'


def module(suffix):
    path=HERE/(PREFIX+suffix)
    raw=path.read_bytes()
    assert len(raw)<32*2**20
    mod=importlib.util.module_from_spec(importlib.util.spec_from_file_location('_actual48'+suffix.replace('-','_'),path))
    exec(compile(raw,str(path),'exec'),mod.__dict__)
    return mod,hashlib.sha256(raw).hexdigest()


def main():
    sys.dont_write_bytecode=True
    os.sched_setaffinity(0,{43})
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s metadata bound')))
    signal.alarm(120)
    began=time.monotonic()
    mapping,mapping_sha=module('-root-reader-prep-v1.py')
    reader,reader_sha=module('-reader-v1.py')
    reads=mapping.Reads()
    paths,pins,values=mapping.collect(reads)
    plan=values['operation_plan']
    assert reader_sha==plan['source_sha256'][str(HERE/(PREFIX+'-reader-v1.py'))]
    assert values['receipt']['exit_code']==0 and values['receipt']['timed_out'] is False
    assert pins[str(paths['reference_result'])]==plan['gradient_validation']['reference_result']['sha256']
    plan_sha=pins[str(paths['operation_plan'])]
    route=reader.verify_route(values,plan,plan_sha)
    verify,derivation=reader.derived_verify()
    counts=verify(values['result'],[values[f'cache{rank}'] for rank in range(6)],
                  [values[f'state{rank}'] for rank in range(6)],values['controller'],plan,values['fixture'],plan_sha)
    for rank in range(6):
        rows=reads.json(mapping.JOB/f'worker/rank{rank}.json')
        assert rows['rank']==rank and rows['rows']==values['result']['per_rank'][rank]['rows']
    comparison=reader.compare_rows(values['reference_result'],values['result'])
    old,new=values['reference_result'],values['result']
    old_loop,new_loop=old['measured_loop'],new['measured_loop']
    phase_names=('forward_seconds','backward_seconds','gradient_validation_clip_seconds','optimizer_seconds','final_sync_wait_seconds')
    phases=[]
    divergence=[]
    for rank in range(6):
        prior,current=old['per_rank'][rank]['rows'],new['per_rank'][rank]['rows']
        a={key:sum(row[key] for row in prior[1:]) for key in phase_names}
        b={key:sum(row[key] for row in current[1:]) for key in phase_names}
        phases.append(dict(rank=rank,reference_seconds=a,candidate_seconds=b,
                           change_seconds={key:b[key]-a[key] for key in phase_names},
                           reference_peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in prior),
                           candidate_peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in current),
                           cap_bytes=(30 if rank in (0,1,5) else 23)*2**30))
        for index,(a,b) in enumerate(zip(prior,current)):
            fields=[key for key in ('gradient_sha256','global_loss_contribution','adapter_grad_norm','nonzero_lora_a_gradient_count') if a[key]!=b[key]]
            if fields:
                divergence.append(dict(rank=rank,repetition=index,fields=fields,reference={key:a[key] for key in fields},candidate={key:b[key] for key in fields}))
                break
    speedup=100*(new_loop['input_tokens_per_second']/old_loop['input_tokens_per_second']-1)
    prepare_next=comparison['all294_rows_exact'] and speedup>0
    templates=mapping.create_templates(reads,paths,pins)
    result=dict(status='ACTUAL48_METADATA_COUNTS_ROUTE_PASS_'+('EXACT_TRAJECTORY_PASS' if comparison['all294_rows_exact'] else 'EXACT_TRAJECTORY_DIFFERENCE_INVESTIGATE'),
                receipt=values['receipt'],controller=values['controller'],counts=counts,route=route,
                trajectory=comparison,first_local_divergence_by_rank=divergence,
                performance=dict(reference=old_loop,candidate=new_loop,throughput_change_pct=speedup,
                                 time_change_pct=100*(new_loop['seconds']/old_loop['seconds']-1),
                                 energy_change_pct=100*(new_loop['joules']/old_loop['joules']-1),
                                 comparison_scope='Initial screen against retained older AV48 control, not contemporaneous matched performance qualification'),
                phases=phases,source_derivation=derivation,source_archive_verified=False,root_runtime_gate_verified=False,
                frozen_reader_formally_admitted=False,root_reader_mapping_status=templates['status'],
                source_only432_preparation_eligible=prepare_next,dispatch_allowed=False,
                endpoint_payload_verified=False,quality_promoted=False,absolute_numerics_qualified=False,
                holds=['Root actual closed-source archive hashes and six-GPU runtime gate pending.',
                       'Endpoint payload/Adam scalar/finiteness/all-rank exact equality unexamined.',
                       'Attention numerical and full training-quality holds remain; no quality inheritance.'],
                source_pins=dict(reader_sha256=reader_sha,mapping_sha256=mapping_sha),metadata_inventory=reads.inventory,
                metadata_bytes_read=reads.bytes,CPU=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-began,
                                                     peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                framework_imports=0,tensor_payload_reads=0,GPU_calls=0,automatic_promotion=False,goal_complete=False)
    assert not any(name in sys.modules for name in ('torch','numpy','safetensors','transformers'))
    output=HERE/(PREFIX+'-independent-metadata-readout-v1.json')
    with output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:result[key] for key in ('status','trajectory','performance','source_only432_preparation_eligible','metadata_bytes_read','CPU')}))


if __name__ == '__main__':
    main()
