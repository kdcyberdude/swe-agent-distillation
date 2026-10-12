"""Source-only preparation; no actor/framework imports or runtime dispatch."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='grpo31-vllm-megakernel-resume-20261011-scheduler-'
RUNNER=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py'
RUNNER_SHA='174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce'


def install_on_runner(runner, native_module, *, cuda, policy_epoch, root_admitted=False):
    """Only root's owned actor calls this after its existing lifecycle admission."""
    if not root_admitted:
        raise ValueError('Root lifecycle admission required; no authority issued here')
    import types
    assert Path(native_module.__file__).resolve()==RUNNER.resolve()
    packet=json.loads((HERE/(PREFIX+'packet-v1.json')).read_text())
    assert hashlib.sha256(RUNNER.read_bytes()).hexdigest()==RUNNER_SHA
    source=Path(packet['private_method']['source_path']).read_bytes()
    assert hashlib.sha256(source).hexdigest()==packet['private_method']['sha256']
    profile_path=HERE/(PREFIX+'profile-v1.py')
    profile_raw=profile_path.read_bytes()
    assert hashlib.sha256(profile_raw).hexdigest()==packet['source_pins'][str(profile_path)]['sha256']
    namespace={'__name__':'_grpo31_owned_decode_observer'}
    exec(compile(profile_raw,str(profile_path),'exec'),namespace)
    method_globals=dict(vars(native_module))
    exec(compile(source,str(packet['private_method']['source_path']),'exec'),method_globals)
    assert not hasattr(runner,'_grpo31_decode_profile')
    original=runner.execute_model
    observer=namespace['DecodeProfile'](cuda=cuda,policy_epoch=policy_epoch,enabled=True)
    runner._grpo31_decode_profile=observer
    runner.execute_model=types.MethodType(method_globals['execute_model'],runner)
    def restore():
        result=observer.retire()  # Requires root's completed native stream joins.
        runner.execute_model=original
        del runner._grpo31_decode_profile
        return result
    return observer,restore


def prepare():
    raw=RUNNER.read_bytes()
    assert len(raw)<1024*1024 and hashlib.sha256(raw).hexdigest()==RUNNER_SHA
    source=raw.decode()
    owner=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and
               any(isinstance(m,ast.FunctionDef) and m.name=='execute_model' for m in n.body))
    method=next(m for m in owner.body if isinstance(m,ast.FunctionDef) and m.name=='execute_model')
    original=ast.get_source_segment(source,method)
    begin=original.index('        # Run model.\n')
    finish=original.index('        self.kv_connector.finish_forward()\n',begin)+len('        self.kv_connector.finish_forward()\n')
    region=original[begin:finish]
    replacement=('        _decode_probe = getattr(self, "_grpo31_decode_profile", None)\n'
      '        _decode_ticket = (_decode_probe.begin(self, scheduler_output, batch_req_state, batch_desc, dummy_run)\n'
      '                          if _decode_probe is not None else None)\n'
      '        try:\n'+''.join('    '+line if line.strip() else line for line in region.splitlines(keepends=True))+
      '        finally:\n'
      '            if _decode_probe is not None:\n'
      '                _decode_probe.end(_decode_ticket)\n')
    patched=original.replace(region,replacement)
    assert patched.replace(replacement,region)==original
    # Preserve the original inference-mode decorator on the instance-private method.
    assert [ast.unparse(d) for d in method.decorator_list]==['torch.inference_mode()']
    patched='@torch.inference_mode()\n'+patched
    ast.parse(patched)
    (HERE/(PREFIX+'execute-model-source-v1.py')).write_text(patched+'\n')
    sources=[RUNNER,HERE/(PREFIX+'profile-v1.py'),Path(__file__),
      HERE/'grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-readout-guide-v1.md',
      HERE/'grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-root-library-authority-v1.json',
      HERE/'grpo31-native-M2-cache-actual-readout-resume-20261011-summary-v1.json',
      HERE/'grpo31-native-M2-cache-metadata-recovery-resume-20261011-runtime-v1.py',
      ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',
      ROOT/'benchmarks/training_perf/context_contract.json',ROOT/'grpo_workstation_lab/inventory/hardware.json']
    pins={}
    for path in sources:
        assert path.stat().st_size<1024*1024
        data=path.read_bytes();pins[str(path)]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    packet=dict(schema='grpo31_native_decode_profile_preparation_v1',status='PREPARED_ROOT_ADMISSION_ONLY',
      source_pins=pins,source_bytes=sum(v['bytes'] for v in pins.values()),source_inverse=True,
      private_method=dict(class_name=owner.name,name='execute_model',source_path=str(HERE/(PREFIX+'execute-model-source-v1.py')),
        sha256=hashlib.sha256((patched+'\n').encode()).hexdigest(),original_region=region,patched_region=replacement),
      inherited_actor='grpo31-native-M2-cache-metadata-recovery-resume-20261011',
      task=dict(number=6,instance_id='rich_3882',seeds=list(range(2026092900,2026092906)),original_output_cap=2048,
        concurrency=2,context_combined=32768,forced_long_generation=False),
      resources=dict(root_admission_only=True,actor_physical_GPUs=[0],
        actor_GPU_UUIDs=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'],
        actor_VRAM_total_cap_GiB=29,actor_host_RAM_cap_GiB=64,actor_CPU_count=8,
        actor_startup_plus_request_timeout_seconds=600,profiler_collection_seconds=30,profiler_steps=64,
        profiler_CUDA_events_max=128,profiler_incremental_VRAM_cap_MiB=64,
        profiler_export_bytes_max=262144,profiler_no_trace=True,
        TP2_successor_GPU_UUIDs=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'],
        TP2_successor_VRAM_cap_GiB_per_rank=24,TP2_successor_requires_separate_root_admission=True),
      current_identity_reuse='Retained same-boot interpreter/library authority with fresh bounded stat/PID/UUID checks; no full rehash',
      binding='Root compiles private method with installed module globals, preserves its original decorators, attaches DecodeProfile after native runner initialization; register actual native IDs after existing rendered-body/current-policy join',
      retirement='Stop collecting only; requests continue unchanged. Root joins owned streams after completion, calls retire, exports within256KiB, detaches observer, then stops only exact owned actor cgroup and releases lease.',
      runtime_validation=False,framework_GPU_model_reads=0)
    (HERE/(PREFIX+'packet-v1.json')).write_text(json.dumps(packet,indent=2)+'\n')
    return packet


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
    if args.prepare:
        row=prepare();print(json.dumps({'status':row['status'],'source_bytes':row['source_bytes'],'inverse':True}))
    else:print('DEFAULT_OFF_SOURCE_ONLY')
