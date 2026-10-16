"""Original strict600s controller and fine observer for the40% candidate."""
import argparse
from contextlib import contextmanager
import importlib.util
import inspect
import textwrap
from pathlib import Path

HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

base=load(HERE/'small_sft20_sustained_controller_v4.py','sft40_controller_parent')
base.BUILD=Path('/alex/gemma_swe_artifacts/small_sft50_20261015/pm-collector-build-v5')
original_load=base.load

def selected(path,name):
    if path.name=='small_sft20_fine_observer_v2.py':
        return load(HERE/'small_sft_util50_projection_observer_2ms.py',name)
    if path.name=='small_sft20_counter_windows.py':return load(HERE/'small_sft50_counter_windows.py',name)
    return original_load(path,name)
base.load=selected


def transform(function,seams):
    source=inspect.getsource(function);changed=source
    for before,after in seams:
        if changed.count(before)!=1:
            raise ValueError('Unique source seam required: '+before)
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    if inverse!=source:raise ValueError('Source inverse failed')
    scope=dict(base.__dict__)
    exec(compile(textwrap.dedent(changed),str(__file__)+':'+function.__name__,'exec'),scope)
    return scope[function.__name__]

# Faster updates need >4096 retained records; event lifetimes and work stay unchanged.
base.Bridge.ingress=transform(base.Bridge.ingress,[('record_cap=4096','record_cap=32768')])
base.analyze=transform(base.analyze,[('threshold_pct=20','threshold_pct=50'),
    ('row["MFU_lower_pct"] > 20','row["MFU_lower_pct"] > 50'),
    ('all_windows_over_20_pct','all_windows_over_50_pct'),
    ('records_per_update = 38','records_per_update = 142'),
    ('value.get("fine_observer_version") == 3','value.get("fine_observer_version") == 4'),
    ('value.get("grouped_scope_size") == 3','value.get("grouped_scope_size") == 1')])
prefix=load(HERE/'small_sft50_counter_windows.py','sft50_prefix_integrity')
base.__dict__['_prefix_records']=prefix.prefix_records
base.screen_analyze=transform(base.screen_analyze,[
    ('all_windows_over_20_pct','all_windows_over_50_pct'),
    ('        samples = five.validate_raw_five(records)','        records = _prefix_records(records)\n        samples = five.validate_raw_five(records)'),
    ('value.get("fine_observer_version") == 3','value.get("fine_observer_version") == 4'),
    ('value.get("grouped_scope_size") == 3','value.get("grouped_scope_size") == 1'),
    ('value["retained_event_count"] == 152 and len(events) == 76','value["retained_event_count"] == 568 and len(events) == 284'),
    ('len(current) == 38','len(current) == 142'),
    ('fine_observer_version=3, grouped_scope_size=3, records_per_update=38','fine_observer_version=4, grouped_scope_size=1, records_per_update=142')])
controller=transform(base.controller,[
    ('small_sft20_pm_collector','small_sft50_pm_collector'),
    ('        require(trainer.returncode == 0 and released, "Sustained trainer did not complete")\n',
     '        require(trainer.returncode == 0 and released, "Sustained trainer did not complete")\n        time.sleep(15)  # Prospective complete trailing guard, outside measured window.\n'),
    ('small_sft20_sustained_worker_v4.py','small_sft_util50_projection_2ms_worker.py'),
    ('exceed20% useful MFU','exceed50% useful MFU'),
    ('all_windows_over_20_pct=report["all_windows_over_20_pct"]',
     'all_windows_over_50_pct=report["all_windows_over_50_pct"]')])




def ready600(stop,start,seconds,bridge):
    return (stop-start>=seconds and bridge.inner is not None and bridge.ingress_record is not None
            and bridge.inner.observed_end_ns>=bridge.ingress_record['start_ns']+int(seconds*1_000_000_000))

def checkpoint_two(parameters,names,optimizer,output,rank,repetition):
    if repetition==2:
        from training_state import export_training_state
        path=output/'update2';path.mkdir(exist_ok=True)
        export_training_state(parameters,names,optimizer,path,rank,gather_adapters=False)

def allocator_snapshot(torch):
    stats=torch.cuda.memory_stats()
    return {key:stats[key] for key in ('num_alloc_retries','num_ooms',
        'allocated_bytes.all.current','reserved_bytes.all.current')}

# Retain allocator pressure per update; reads add no device synchronization.
base.__dict__.update(_allocator_snapshot=allocator_snapshot, _checkpoint_two=checkpoint_two, _ready600=ready600)
base.bind_main=transform(base.bind_main,[('    edits = [\n', '    edits = [\n        (\'            optimizer.step()\\n\', \'            optimizer.step()\\n            _checkpoint_two(parameters, parameter_names, optimizer, args.output, rank, repetition)\\n\', 1),\n        (\'        rows.append(row)\\n\', "        row[\'allocator\'] = _allocator_snapshot(torch)\\n        rows.append(row)\\n", 1),\n'), ('    extra = {}', '    extra = {"_allocator_snapshot": _allocator_snapshot, "_checkpoint_two": _checkpoint_two, "_ready600": _ready600}'), ('    instrumented = query.frozen.private(original, bridge, edits, globals_override=extra)', '    if screen_updates is None:\n        edits.append(("int(rank == 0 and stop[\'monotonic_seconds\'] - measured_loop_start[\'monotonic_seconds\'] >= args.minimum_training_seconds)", "int(_ready600(stop[\'monotonic_seconds\'], measured_loop_start[\'monotonic_seconds\'], args.minimum_training_seconds, _sft600))", 1))\n    edits.append((\'            dist.broadcast(finished, src=0)\\n\', \'            dist.all_reduce(finished, op=dist.ReduceOp.MIN)\\n\', 1))\n    instrumented = query.frozen.private(original, bridge, edits, globals_override=extra)')])


def bind_main(original,*args,**kwargs):
    bound=base.bind_main(original,*args,**kwargs)
    def run():
        import torch
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        with load(HERE/'small_sft_util50_compact_mask.py','sft50_mask').binding(torch,gemma) as mask_state, \
             load(HERE/'small_sft_util50_ple_replay.py','sft50_ple').binding(torch,gemma) as ple_state, \
             load(HERE/'small_sft_util50_bank12_binding.py','sft40_mlp').binding(torch,gemma,enabled=True) as state, \
             load(HERE.parent/'small_sft_rmsnorm.py','sft40_norm').binding(torch,gemma,enabled=True):
            bound()
        output,rank=args[:2]
        base.write(output/f'rank{rank}.mlp-replay.json',{k:v for k,v in state.items() if k!='outputs'})
        base.write(output/f'rank{rank}.mask.json',mask_state)
        base.write(output/f'rank{rank}.ple-replay.json',ple_state)
    return run


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--screen-updates',type=int,choices=(2,));a=p.parse_args()
    controller(a.output.resolve(),'hybrid',attention_cache=True,
        snapshot_update17=a.screen_updates is None,fine_observer=True,screen_updates=a.screen_updates)

if __name__=='__main__':main()
