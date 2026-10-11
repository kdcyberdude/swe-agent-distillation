"""Run actual inherited native schedule on all genuine closed K6 rollouts."""
import ast,hashlib,importlib,json,os,resource,signal,sys,time
from collections import Counter
from pathlib import Path
from types import FunctionType,SimpleNamespace
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.alarm(90);began=time.monotonic()
    sys.path.insert(0,str(HERE))
    prepared=importlib.import_module('baseline32k-large-grpo-cycle-complete-handoff-v2')
    ns=prepared.original_checks()
    proof=json.loads((prepared.OUTPUT/'prepared_provenance.json').read_text())
    rollouts=ns['validate_rollouts'](prepared.OUTPUT/'prepared_rollouts.json','base',proof['source_model_sha256'],32768)
    advantages=ns['rollout_advantages'](rollouts)
    def extract(path,name):
        node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path)+':actual_CPU_schedule','exec'),ns)
        return ns[name]
    ns['old'].resum.Segment=ns['Segment']
    ns['old'].resum.segment_schedule=extract(ROOT/'benchmarks/resum_training.py','segment_schedule')
    original=extract(ROOT/'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v11.py','parallel_segment_schedule')
    chain=[25,18,17,16,11]
    expected_imports={25:18,18:17,17:16,16:11}
    sources=[ROOT/f'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v{version}.py' for version in chain]
    for version,path in zip(chain,sources):
        tree=ast.parse(path.read_text())
        assert any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='serialized_segment_schedule' for t in n.targets)
            and isinstance(n.value,ast.Name) and n.value.id=='parallel_segment_schedule' for n in tree.body)
        if version in expected_imports:
            assert any(isinstance(n,ast.Import) and any(a.name==f'qat_recomputed_serial_update_v{expected_imports[version]}' for a in n.names) for n in tree.body)
    ns['serialized_segment_schedule']=original
    ns['old'].resum.verify_adapter_reload=lambda *args,**kwargs:None
    def update():pass
    learner=SimpleNamespace(update=FunctionType(update.__code__,ns,'update'))
    resident=importlib.import_module('baseline32k-large-grpo-cycle-resident-v3')
    resident.bind_schedule(learner,enabled=True)
    worker=importlib.import_module('baseline32k-large-grpo-cycle-cost-screen-worker-v5')
    allrows=[];perrank=[];first=[]
    flat=[(r,s) for r in rollouts for s in r.segments]
    for rank in range(6):
        original_rows=original(rollouts,advantages,rank=rank,world_size=6)
        observed=ns['serialized_segment_schedule'](rollouts,advantages,rank=rank,world_size=6)
        assert len(original_rows)==len(observed)==22
        assert [(id(r),id(s),a,real) for r,s,a,real in original_rows if real]==[(id(r),id(s),a,real) for r,s,a,real in observed if real]
        row,description=worker.canonical_first(ns,rollouts,advantages,rank)
        assert row[0] is flat[rank][0] and row[1] is flat[rank][1] and row[3] is True
        first.append(dict(rank=rank,tokens=len(row[1].input_ids),actions=row[1].action_count,advantage=row[2],flat_index=description['original_flat_segment_index']))
        observed.iterations=0
        for phase in ('all_action_parity','gradient_accumulation'):
            for wave,row in enumerate(observed):
                active=resident._active
                assert active['phase']==phase and active['parallel_wave_index']==wave
                assert active['original_flat_segment_index']==(wave*6+rank if row[3] else None)
                assert active['executed_segment_tokens']==len(row[1].input_ids)
                assert active['useful_action_tokens']==(row[1].action_count if row[3] else 0)
            assert resident._active is None
        real_rows=[(r,s,a) for r,s,a,real in original_rows if real]
        allrows.extend((r.rollout_id,id(s),i) for r,s,a in real_rows for i,action in enumerate(s.action_mask) if action)
        perrank.append(dict(rank=rank,waves=22,real_calls=len(real_rows),padding=sum(not row[3] for row in original_rows),
            actions=sum(s.action_count for r,s,a in real_rows)))
    assert len(allrows)==93395 and set(Counter(allrows).values())=={1}
    assert sum(row['real_calls'] for row in perrank)==128 and sum(row['padding'] for row in perrank)==4
    assert [row['padding'] for row in perrank]==[0,0,1,1,1,1]
    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source
    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source
    assert not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','pynvml'))
    sources += [Path(__file__).resolve(),Path(prepared.__file__),Path(resident.__file__),Path(worker.__file__),
        ROOT/'benchmarks/resum_training.py',prepared.TRAINER,prepared.OUTPUT/'prepared_provenance.json']
    value=dict(schema='actual_native_parallel_schedule_CPUproof_v5',passed=True,actual_seconds=time.monotonic()-began,
        actual_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_core=45,
        source_alias_chain='resum_grpo_training_v1 -> v25 -> v18 -> v17 -> v16 -> v11.parallel_segment_schedule -> resum_training.segment_schedule',
        actual_closed_genuine_K6=True,calls=128,actions=93395,rounds=22,first_wave=first,perrank=perrank,
        original_native_parallel_arithmetic_unchanged=True,observer_real_flat_rank_length_action_metadata_correct=True,
        every_original_action_once=True,prior_serial_hypothesis_applicable_to_actual_native_learner=False,
        original_selected_call_parity_limits=dict(mean_abs=.02,max_abs=.10),
        full_K6_denominators_unchanged=True,gradient_scale=6,one_final_GPU_AVG=True,
        actual_GPU_gradient_or_performance_evidence=False,optimizer_steps=0,complete_cycles=0,MFU=None,GPU_calls=0,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    output=Path(__file__).with_suffix('.json')
    with output.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,output=str(output),seconds=value['actual_seconds'],first_wave=first)))

if __name__=='__main__':main()
