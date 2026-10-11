"""Bounded actual-source inverse and represented-metadata arithmetic fixtures."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def ref(path):
    path = Path(path)
    assert path.stat().st_size<=2**20
    raw = path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    spec = importlib.util.spec_from_file_location('_CPU_'+Path(path).stem.replace('-','_'),path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def proof():
    began = time.monotonic()
    observer_path = HERE/'baseline32k-inference600-observer-v1.py'
    api = load(observer_path)
    source_pins = []
    for backend,path in (
        ('classic',ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'),
        ('staged_v5',ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py')):
        pinned = ref(path)
        raw = path.read_text()
        candidate,checked = api.instrument_source(raw,backend)
        compile(candidate,str(path)+':CPU-compile-only','exec')
        assert checked['whole_source_inverse'] and checked['head_branches']==2
        assert checked['source_sha256']==pinned['sha256']
        source_pins.append(dict(backend=backend,source=pinned,checks=checked))
    earned_path = HERE/'baseline32k-small-grpo-cycle-flops-source-readout-v1.json'
    earned_ref = ref(earned_path)
    shape = json.loads(earned_path.read_text())['shape_report']
    geometry = api.small_geometry(shape,source_ref=earned_ref)
    original_path = HERE/'baseline32k-small-grpo-cycle-flops-v1.py'
    reference = load(original_path)
    for start,end in ((0,1),(0,512),(500,530),(32700,32768)):
        assert api.body_flops(geometry,start,end)==reference.body_work(shape,start,end)
    assert geometry['linear']==3764355072 and geometry['head_per_row']==805306368
    # A represented forward shape fixture: no actual large-model weight read.
    toy = api.forward_geometry([(8,4),(4,8)],[(2,4,8)],[(16,2)],(8,4),
        source_ref=dict(scope='CPU shape fixture only'),extra_linear=12)
    assert toy['linear']==188 and toy['head_per_row']==64
    assert api.body_flops(toy,0,4)==864
    checks = ['actual_classic_and_staged_source_compiled_without_execution',
        'whole_source_inverse_preserves_native_math', 'small_earned_geometry_matches_original_reader',
        'forward_shape_sum_excludes_backward_and_sampler_expansion']

    serial = 0
    def row(phase, metadata, a, b, *, joined=True, ms=1):
        nonlocal serial
        serial += 1
        return dict(record_id=f'0:CPU_fixture:{serial}',gpu=0,phase=phase,metadata=metadata,
            host_begin=a,host_completed=b,cuda_ms=ms,stream_join_verified=joined)
    def body(request,a,b,start,end,known=True):
        return row('body',dict(body_geometry_known=known,queries=[dict(
            request_id=request,epoch='CPU_fixture',start=start,end=end)]),a,b)
    def reader():
        return api.MinuteFlops(t0=1000,t0_UTC='CPU_fixture_UTC',geometries={0:toy},active_gpus=[0])
    full = reader()
    for minute in range(10):
        a=1000+60*minute+1
        full.add(body('continuous',a,a+.01,minute,minute+1))
        head = row('head',dict(executed_rows=1),a+.02,a+.03)
        full.add(head,head_commit=dict(record_id=head['record_id'],actual_committed=True,returned_rows=1))
    # Cache prefix[0,7) is never submitted. Body replay counts only once.
    full.add(body('cached',1002,1002.01,7,8))
    full.add(body('continuous',1003,1003.01,0,1))
    discarded = row('head',dict(executed_rows=1),1004,1004.01)
    full.add(discarded,head_commit=dict(record_id=discarded['record_id'],actual_committed=True,returned_rows=0))
    full.add(row('sampler',dict(expanded_sampler_rows=1000000),1005,1005.01))
    exact = full.finish(observed_end=1600,capture_complete=True)
    assert exact['complete600_capture'] and len(exact['windows'])==10
    assert all(w['full_six_hardware']['MFU_pct'] is not None for w in exact['windows'])
    assert exact['whole']['active_allocation']['MFU_pct']/exact['whole']['full_six_hardware']['MFU_pct']==sum(api.BF16_TFLOPS)/api.BF16_TFLOPS[0]
    assert exact['full_six_peak_TFLOPS']==1124.1 and not exact['qualified']
    assert full.excluded==api.body_flops(toy,0,1)+toy['head_per_row']
    assert exact['whole']['full_six_hardware']['useful_FLOPs_lower']==sum(
        api.body_flops(toy,k,k+1)+toy['head_per_row'] for k in range(10))+api.body_flops(toy,7,8)
    partial = full.finish(observed_end=1599.999,capture_complete=True)
    assert not partial['complete600_capture'] and partial['whole']['full_six_hardware']['MFU_pct'] is None
    absent_end = full.finish(observed_end=None,capture_complete=True)
    assert not absent_end['complete600_capture'] and absent_end['whole']['full_six_hardware']['MFU_pct'] is None
    checks += ['exact600_and_all_ten_windows','active_and_reserved_six_denominators',
        'cache_prefix_and_body_replay_excluded','discarded_head_excluded','sampler_expansion_adds_no_body_work',
        'partial600_does_not_claim_completion']

    boundary = reader()
    boundary.add(body('straddle',1059.99,1060.01,0,1))
    result = boundary.finish(observed_end=1600,capture_complete=True)
    f = api.body_flops(toy,0,1)
    assert result['whole']['full_six_hardware']['useful_FLOPs_lower']==f
    for minute in (0,1):
        bounds = result['windows'][minute]['full_six_hardware']
        assert bounds['useful_FLOPs_lower']==0 and bounds['useful_FLOPs_upper']==f and bounds['MFU_pct'] is None
    for a,b,joined in ((None,None,True),(1001,1001,True),(1001,1002,False)):
        unknown = reader()
        unknown.add(body('unplaced',a,b,0,1))
        # Stream join absence is explicitly a timing coverage gap.
        if not joined:
            unknown = reader()
            r = body('unjoined',a,b,0,1)
            r['stream_join_verified'] = False
            unknown.add(r)
        report = unknown.finish(observed_end=1600,capture_complete=True)
        assert report['whole']['full_six_hardware']['MFU_pct'] is None
        assert not report['full_hardware_threshold_lower_bound_met']
    missing = reader()
    missing.add(body('fast_unknown',1001,1002,0,1,known=False))
    missing.add(row('head',dict(executed_rows=1),1003,1004))
    report = missing.finish(observed_end=1600,capture_complete=True)
    assert report['whole']['full_six_hardware']['useful_FLOPs_upper'] is None
    checks += ['minute_straddles_give_bounds_not_uniform_interpolation','zero_unknown_or_unjoined_time_remains_unknown',
        'unknown_fast_prefill_geometry_and_uncommitted_head_remain_unknown']

    scalar=api.MinuteFlops(t0=1000,t0_UTC='CPU_fixture_UTC',geometries={},active_gpus=[0,2])
    for gpu,work in ((0,188),(2,376)):
        for minute in range(10):
            event=dict(record_id=f'{gpu}:SFT_CPU_fixture:{minute+1}',gpu=gpu,
                host_begin=1001+60*minute,host_completed=1002+60*minute,
                time_bounds_verified=True,stream_join_verified=True)
            scalar.add_work(event,useful_flops=work,executed_flops=work)
    replay=dict(record_id='0:SFT_CPU_fixture:11',gpu=0,host_begin=1003,host_completed=1004,
                time_bounds_verified=True,stream_join_verified=True)
    scalar.add_work(replay,useful_flops=0,executed_flops=188)
    sft=scalar.finish(observed_end=1600,capture_complete=True)
    assert sft['whole']['full_six_hardware']['useful_FLOPs_lower']==5640
    assert sft['compute_GPUs']==[0,2] and scalar.excluded==188
    assert all(w['full_six_hardware']['MFU_pct'] is not None for w in sft['windows'])
    unknown_vjp=dict(replay,record_id='0:SFT_CPU_fixture:12',host_begin=1061,host_completed=1062)
    scalar.add_work(unknown_vjp,useful_flops=None)
    sft=scalar.finish(observed_end=1600,capture_complete=True)
    assert sft['windows'][1]['full_six_hardware']['MFU_pct'] is None
    assert sft['windows'][1]['full_six_hardware']['useful_FLOPs_upper'] is None
    assert sft['windows'][0]['full_six_hardware']['MFU_pct'] is not None
    checks += ['shared_scalar_FW_VJP_adapter_entry_two_GPU_same_windows',
        'replay_scalar_zero_credit','unknown_VJP_null_only_affected_window_and_whole']

    class Clock:
        value=1000.
        def __call__(self):
            return self.value
    clock=Clock()
    class Event:
        created=0
        ready=True
        def __init__(self,**kwargs):
            Event.created+=1
        def record(self,stream):
            self.timestamp=clock.value
        def query(self):
            return self.ready
        def elapsed_time(self,end):
            return (end.timestamp-self.timestamp)*1000
    cuda=NS(Event=Event,current_stream=lambda:'CPU_fixture_stream')
    outputs=[]
    observer=api.Observer(enabled=True,cuda=cuda,sink=outputs.append,gpu=0,
        policy_epoch='CPU_fixture',stream_join_verified=True,clock=clock,slots=2)
    observer.start_window(t0=1000,t0_UTC='CPU_fixture_UTC')
    observer.register('prefill',prompt_tokens=1000,granted_output=4,policy_epoch='CPU_fixture')
    observer.register('decode',prompt_tokens=1000,granted_output=4,policy_epoch='CPU_fixture')
    scheduler=NS(num_scheduled_tokens={'prefill':488,'decode':1},scheduled_spec_decode_tokens={})
    native=NS(input_batch=NS(req_ids=['prefill','decode'],num_computed_tokens_cpu=[512,1001]),
        cache_config=NS(kv_sharing_fast_prefill=False))
    ticket=observer.begin_body_small(native,scheduler,[488,1])
    clock.value+=.01;observer.end(ticket);observer.poll()
    assert [q['phase'] for q in outputs[-1]['metadata']['queries']]==['prefill','decode']
    assert outputs[-1]['metadata']['queries'][0]['start']==512
    ticket=observer.begin_head(native,NS(shape=(2,4)))
    clock.value+=.01;observer.end(ticket);observer.poll()
    assert outputs[-1]['metadata']['body_record_id']==outputs[-2]['record_id']
    assert outputs[-1]['metadata']['request_ids']==['prefill','decode']
    batch=NS(req_ids=['decode'],num_computed_tokens_np=[1001],num_scheduled_tokens=[1],
        num_tokens=1,num_tokens_after_padding=8,num_draft_tokens=0,fast_prefill=None)
    ticket=observer.begin_body_large(native,scheduler,batch,False)
    clock.value+=.01;observer.end(ticket);observer.poll()
    assert outputs[-1]['metadata']['padded_tokens']==8 and outputs[-1]['metadata']['queries'][0]['end']==1002
    for _ in range(1000):
        ticket=observer.begin('sampler',{})
        clock.value+=.001;observer.end(ticket);observer.poll()
    assert Event.created==4 and not observer.pending and len(observer.free)==2
    assert observer.begin_body_large(native,scheduler,batch,True) is None and observer.latest is None
    assert observer.begin_head(native,NS(shape=(1,4))) is None
    Event.ready=False
    for _ in range(2):
        ticket=observer.begin('sampler',{});observer.end(ticket)
    assert observer.begin('sampler',{}) is None and observer.errors
    assert not observer.close()['complete']
    Event.ready=True
    assert api.Observer().begin('body',{}) is None
    clock.value=1600
    assert observer.begin('body',{}) is None
    checks += ['actual_native_CPU_attribute_seams_mixed_prefill_decode','padding_not_scheduled_body_work',
        'event_pool_reused1000times_four_event_objects','pool_exhaustion_is_incomplete_without_sync',
        'dummy_run_never_inherits_stale_head_metadata','default_off_and_no_new_records_after600']
    assert not any(name in sys.modules for name in ('torch','vllm','cuda'))
    result=dict(passed=True,blockers=[],CPU_only=True,mathematical_fixtures_only=True,
        actual_runtime_compatibility_qualified=False,dispatch_allowed=False,qualified_sustained_result=False,
        checks=checks,observer_source=ref(observer_path),native_source_checks=source_pins,
        earned_small_geometry=earned_ref,original_small_FLOP_reader=ref(original_path),
        represented_small_body_linear_FLOPs_per_query=geometry['linear'],
        represented_small_full_head_FLOPs_per_row=geometry['head_per_row'],
        large_served_forward_geometry='Unknown until actual per-device projection/attention/head/LoRA metadata is root-pinned; toy fixture is not model evidence.',
        retained_event_objects_tested=Event.created,ten_windows_tested=10,
        CPU_affinity=[44],RAM_limit_bytes=512*2**20,elapsed_seconds=time.monotonic()-began,
        GPU_framework_Docker_network_model_episode_payload_calls=0,
        remaining_runtime_dependencies=['Root binds native stream/owner/source/clock evidence after warmup.',
            'Actual sampler/delivered-head commitment join by observation ID.',
            'Served large per-device forward geometry, no SFT backward division.',
            'All-six same600s bandwidth/power/energy capture and measured observer overhead.',
            'Numerical/inference-quality qualification and honest workload/allocation cohort.'])
    out=HERE/'baseline32k-inference600-observer-CPUproof-v1.json'
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,proof=ref(out),checks=len(checks),seconds=result['elapsed_seconds'])))


if __name__=='__main__':
    assert os.sched_getaffinity(0)=={44}
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    signal.alarm(180)
    proof()
