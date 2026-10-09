"""Held raw-owner original-update1+2 diagnostic; GPU clock calibration unknown."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import time
import sft31_current_cached6_profile_resume_20261009_v2 as observer

HERE, ROOT = observer.HERE, observer.ROOT
PREFIX = "sft31-current-raw-resident-complete-profile-resume-20261009-"
PREP, AP = HERE / (PREFIX + "preparation-v1.json"), HERE / (PREFIX + "admitted-plan-v1.json")
ENTRY = Path(__file__).resolve()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


raw = load(HERE / "sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py", "frozen_raw_training_profile_routes")
basis = raw.original
require, read, sha, write, routed = raw.require, raw.read, raw.sha, raw.write, raw.routed
_HELPERS = None


def observation_sources():
    sources = observer.observation_sources()
    sources["install"] = routed(sources["install"], (
        ("repetition == 6 and rank in range(6)", "repetition in (1, 2) and rank in range(6)"),
        ("/update6/", "/update{repetition}/"), ("'repetition':6,", "'repetition':repetition,"),
        ("('hidden_size','intermediate_size','eps')", "('hidden_size','intermediate_size','eps','in_features','out_features')"),
        ("    return registry\n", "    if _raw_active()['scope'] is not None:\n        wrap(_raw_active()['scope'].owner,'decode_weight','raw_BF16_reconstruction','original.decode_weight',{})\n    registry['repetition'] = repetition\n    return registry\n"),
    ))
    sources["export"] = routed(sources["export"], (
        ("trace = output/f'rank{rank}.trace.json'", "trace = output/f'rank{rank}.update{registry[\"repetition\"]}.trace.json'"),
        ("'profile_update':6,", "'profile_update':registry['repetition'],"),
        ("output/f'rank{rank}.critical-modules.json'", "output/f'rank{rank}.update{registry[\"repetition\"]}.critical-modules.json'"),
        ("'clock_anchors':registry['clock_anchors'],", "'hardware_snapshots':registry['hardware_snapshots'],'GPU_clock_calibration_qualified':False,'GPU_clock_scope':'CPU realtime/monotonic anchors and trace correlation only; cross-rank GPU calibration unknown','clock_anchors':registry['clock_anchors'],"),
    ))
    return sources


def helpers():
    global _HELPERS
    if _HELPERS is None:
        scope = dict(require=require, hashlib=hashlib, Path=Path, time=time, os=os, json=json,
            contextmanager=contextmanager, prior=basis, ADMITTED=AP, _raw_active=lambda: raw.ACTIVE,
            MLP_NAMES=tuple(f'text_model.layers.{i}.mlp' for i in range(60)),
            ANNOTATION_SELECTOR='Original complete update/module/native/FSDP scalar observer plus raw BF16 decoder; shape metadata only, no arithmetic/stream/scheduler changes')
        sources = observation_sources()
        for name, source in sources.items(): exec(compile(source, str(ENTRY)+':'+name, 'exec'), scope)
        _HELPERS = {name: scope[name] for name in sources}
        scope['fork_source'] = instrument_source
    return _HELPERS


def instrument_source(source):
    current = raw.training_source(source, 'candidate')
    changed = helpers()['fork_source'](current)
    require(helpers()['inverse_source'](changed) == current, 'Entire raw training profiler-scope inverse')
    before = 'profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)'
    return routed(changed, ((before, 'profiled = args.profile and repetition in (1, 2) and (args.profile_rank is None or rank == args.profile_rank)'),))


def hardware_snapshot(torch, rank):
    import pynvml
    props = torch.cuda.get_device_properties(rank)
    handle = pynvml.nvmlDeviceGetHandleByUUID(("GPU-"+str(props.uuid).removeprefix("GPU-")).encode())
    def value(call):
        try: return call()
        except pynvml.NVMLError as error: return {'unknown': type(error).__name__}
    return dict(clock=observer.clock_anchor(), UUID=str(props.uuid), capability=[props.major, props.minor],
        temperature_C=value(lambda:pynvml.nvmlDeviceGetTemperature(handle,pynvml.NVML_TEMPERATURE_GPU)),
        SM_clock_MHz=value(lambda:pynvml.nvmlDeviceGetClockInfo(handle,pynvml.NVML_CLOCK_SM)),
        memory_clock_MHz=value(lambda:pynvml.nvmlDeviceGetClockInfo(handle,pynvml.NVML_CLOCK_MEM)),
        throttle_reasons=value(lambda:pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)),
        board_power_mW=value(lambda:pynvml.nvmlDeviceGetPowerUsage(handle)),
        allocator_allocated_bytes=torch.cuda.memory_allocated(rank), allocator_reserved_bytes=torch.cuda.memory_reserved(rank),
        allocator_peak_allocated_bytes=torch.cuda.max_memory_allocated(rank), allocator_peak_reserved_bytes=torch.cuda.max_memory_reserved(rank),
        scope='Before/after diagnostic capture point samples; no continuous thermal/clock evidence or CUDA synchronization added')


def install(policy, torch, arithmetic, repetition, rank):
    registry = helpers()['install'](policy, torch, arithmetic, repetition, rank)
    registry['clock_anchors'] = {'before_profile': observer.clock_anchor()}
    registry['hardware_snapshots'] = {'before_profile': hardware_snapshot(torch, rank)}
    registry['runtime_torch'], registry['runtime_rank'] = torch, rank
    return registry


@contextmanager
def observer_context(registry):
    try: yield
    finally:
        if registry is not None:
            try:
                registry['clock_anchors']['after_profile'] = observer.clock_anchor()
                registry['hardware_snapshots']['after_profile'] = hardware_snapshot(registry.pop('runtime_torch'), registry.pop('runtime_rank'))
            finally: helpers()['restore'](registry)


def export(prof, registry, output, rank): helpers()['export'](prof, registry, output, rank)
def restore(registry): helpers()['restore'](registry)


def route_main_source(source):
    current = raw.route_main_source(source)
    before = "    namespace['_raw_training_ready']=_raw_training_ready"
    return routed(current, ((before, before + "\n    namespace.update(_profile_install=_profile_install,_profile_export=_profile_export,_profile_restore=_profile_restore,_profile_observer_context=_profile_observer_context)"),
        ("and '--profile' not in argv and '--capture-attention' not in argv", "and argv.count('--profile')==1 and argv.count('--profile-repetition')==1 and argv[argv.index('--profile-repetition')+1]=='1' and '--profile-rank' not in argv and '--capture-attention' not in argv")))


def admission(path):
    require(Path(path).resolve() == AP, 'Exact held raw complete-update profile')
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True, 'Explicit primary diagnostic admission')
    require(all(plan[k] == v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')), 'Protected profile/workload/caps')
    review = plan['root_source_admission']; require(sha(review['path']) == review['sha256'], 'Independent profile review pin')
    gate_ref = review['raw_training_profile_gate']; require(sha(gate_ref['path']) == gate_ref['sha256'], 'Actual closed training prerequisite decision pin')
    gate = read(gate_ref['path'])
    require(gate['status'] == 'RAW_RESIDENT_ORIGINAL6_COMPLETE_PROFILE_SOURCE_MEMORY_GATE_PASS_NUMERICAL_QUALITY_HELD'
            and all(gate[k] is True for k in ('actual_original6_candidate_completed','memory_envelope_pass','source_objective_220LoRA_Adam_contract_pass','finite_update_diagnostics_pass')),
            'Actual training memory/source/numerical gate must precede profile; no automatic quality reuse')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP):sha(PREP), review['path']:review['sha256'], gate_ref['path']:gate_ref['sha256']}, 'Exact admitted sources and training gate')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Frozen raw profile source changed: '+name)
    require(plan['phase']=='training' and plan['endpoint_updates']=={'control':2,'candidate':2} and plan['GPU_clock_calibration_qualified'] is False, 'Exactly original firsttwo updates and honest clock qualification')
    return plan


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(basis), **globals()}
    exec(compile(inspect.getsource(basis.queued_leases), str(ENTRY)+':original_ancestor_leases', 'exec'), scope)
    return scope['queued_leases'](output, plan, plan_path, mode)


def run(output):
    source = raw.raw_outer_source(inspect.getsource(basis.run))
    before = "    globals_['_raw_training_ready']=_raw_training_ready"
    source = routed(source, ((before, before+"\n    globals_.update(_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context)"),
        ("'ENDPOINTS':{'control':6,'candidate':6}", "'ENDPOINTS':{'control':2,'candidate':2}")))
    scope = {**vars(basis), **vars(raw), **globals(), 'initializer_only_source':instrument_source,
        '_raw_route_init':raw.raw_route_init, '_raw_route_context':raw.raw_route_context,
        '_raw_frozen_weight_flag':raw.raw_frozen_weight_flag, '_raw_enable_host_input_cache':raw.raw_enable_host_input_cache,
        '_raw_init_memory_finish':raw.raw_init_memory_finish, '_raw_training_ready':raw.raw_training_ready}
    exec(compile(source,str(ENTRY)+':original_raw_training_profile_route','exec'),scope)
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*2**20,512*2**20))
    scope['run']('candidate',output)


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',action='store_true');cli.add_argument('--plan',type=Path);cli.add_argument('--mode');cli.add_argument('--output',type=Path);args=cli.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.mode=='candidate' and args.output,'Exact held raw candidate profile route');run(args.output)


if __name__=='__main__':main()
