"""CPU source proof of the three-SM120 allocation delta; no runtime qualification."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

H = Path(__file__).resolve().parent
WORKER = H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v2.py'
OLD = H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v1.py'
PROOF = H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v2.json'
PREP = H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v2.json'
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
         'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
         'GPU-1738707b-dfa6-96df-839a-a291d4272011']


def ref(path):
    assert path.stat().st_size <= 2**20
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    spec = importlib.util.spec_from_file_location('_allocation_source_only', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    began = time.monotonic()
    assert not PROOF.exists() and not PREP.exists()
    assert ref(OLD)['sha256'] == '1d060c7e276c3e070417e9b8e616309f0fd0cfc36de3792749b869e24083af17'
    old = OLD.read_text(); new = WORKER.read_text()
    old_uuid = next(line for line in old.splitlines() if line.startswith('UUIDS='))
    changes = [
        ('Default-off two-update native31B QAT32K CUDA-sharded functional screen.',
         'Default-off two-update native31B QAT32K functional screen on physical GPUs0,1,5; concurrent timings are diagnostic.'),
        (old_uuid, 'UUIDS='+repr(UUIDS)),
        ('range(6)', 'range(3)'),
        ('torch.cuda.device_count()==6', 'torch.cuda.device_count()==3'),
        ('        free,total=torch.cuda.mem_get_info(device);',
         "        assert (prop.major,prop.minor)==(12,0), 'Three admitted SM120 GPUs required'\n        free,total=torch.cuda.mem_get_info(device);"),
        ('all6GPUs', 'all3GPUs'),
        ('len(inputs_seen)<=6', 'len(inputs_seen)<=3'),
        ('BASELINE32K_UNSLOTH_LARGE_SHARDED_ROOT_ALLOWED',
         'BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED'),
        ("    assert os.sched_getaffinity(0)=={0,1,2,3} and os.environ.get('UNSLOTH_ALLOW_CPU')!='1' and Path.cwd()==WORK",
         "    actual_cpu_ids=sorted(os.sched_getaffinity(0))\n    expected_cpu_ids=[int(value) for value in os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')]\n    assert len(actual_cpu_ids)==4 and set(actual_cpu_ids)<=set(range(26)) and actual_cpu_ids==expected_cpu_ids, 'Root-assigned CPU affinity must match exact four-core queue allocation'\n    assert os.environ.get('UNSLOTH_ALLOW_CPU')!='1' and Path.cwd()==WORK"),
        ('baseline32k_unsloth_large_GRPO32K_sharded_actual_v1',
         'baseline32k_unsloth_large_GRPO32K_sharded_actual_v2'),
        ('        started_UTC=utc(),steps=[]',
         '        started_UTC=utc(),actual_CPU_ids=actual_cpu_ids,steps=[]'),
        ('Two actual updates of original native31B W4A16 group32 checkpoint under original100-step schedule/G2 in separate32768-cap singleprocessCUDA-sharded GPU-checkpointing cohort. Actualoccupancy differs fromconfiguredcap; no600s/MFU/bandwidth/quality/convergence claim.',
         'Two actual updates of original native31B W4A16 group32 checkpoint under original100-step schedule/G2 in separate32768-cap singleprocessCUDA-sharded GPU-checkpointing cohort on physicalGPUs0,1,5/logical0,1,2. Concurrent job timings are diagnostic, not isolated performance qualification. Actualoccupancy differs fromconfiguredcap; no600s/MFU/bandwidth/quality/convergence claim.'),
    ]
    expected = old
    for before, after in changes:
        assert before in expected
        expected = expected.replace(before, after)
    assert expected == new
    oldtree, tree = ast.parse(old), ast.parse(new)
    protected = []
    changed_functions = {'synchronize_devices', 'gpu_setup', 'placement_audit', 'install_gradient_audit', 'run'}
    for node in oldtree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in changed_functions:
            actual = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == node.name)
            assert ast.dump(node, include_attributes=False) == ast.dump(actual, include_attributes=False)
            protected.append(node.name)
    worker = load(WORKER)
    assert worker.UUIDS == UUIDS and worker.MAX_SECONDS == 900
    assert worker.MAX_STEPS == 100 and worker.SCREEN_STEPS == 2
    assert worker.MAX_OUTPUT == 2*2**30 and worker.MAX_FILE_RLIMIT == 1126*2**20
    original_proof = json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v1.json').read_text())
    assert original_proof['passed'] and original_proof['worker']['sha256'] == ref(OLD)['sha256']
    # Actual run preamble executed with private CPU/environment metadata only.
    runnode = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    ingress = []
    for node in runnode.body:
        if isinstance(node, ast.Assert) and 'OUTPUT.exists' in ast.unparse(node):
            break
        ingress.append(copy.deepcopy(node))
    code = compile(ast.fix_missing_locations(ast.Module(body=ingress, type_ignores=[])), str(WORKER)+':actual ingress', 'exec')
    env = dict(BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED='1',
               NVIDIA_VISIBLE_DEVICES=','.join(UUIDS), CUDA_VISIBLE_DEVICES=','.join(UUIDS),
               BASELINE32K_EXPECTED_CPU_IDS='8,9,10,11',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    def ingress_case(cpus, supplied):
        fake_path = SimpleNamespace(cwd=lambda:worker.WORK)
        scope = dict(os=SimpleNamespace(environ=supplied, sched_getaffinity=lambda _:set(cpus)),
                     Path=fake_path, WORK=worker.WORK, UUIDS=UUIDS)
        exec(code, scope)
        return scope['actual_cpu_ids']
    assert ingress_case([8,9,10,11], env) == [8,9,10,11]
    alternate = dict(env, BASELINE32K_EXPECTED_CPU_IDS='0,1,2,3')
    assert ingress_case([0,1,2,3], alternate) == [0,1,2,3]
    rejected_cpu = []
    for label, cpus, supplied in [
        ('wrong_exact_CPU_ids', [8,9,10,11], alternate),
        ('wrong_CPU_count', [8,9,10], env),
        ('CPU_outside_pool', [24,25,26,27], dict(env, BASELINE32K_EXPECTED_CPU_IDS='24,25,26,27')),
        ('missing_expected_CPU_env', [8,9,10,11], {k:v for k,v in env.items() if k!='BASELINE32K_EXPECTED_CPU_IDS'}),
        ('wrong_visible_GPU_order', [8,9,10,11], dict(env, CUDA_VISIBLE_DEVICES=','.join(reversed(UUIDS)))),
        ('old_ROOT_flag_only', [8,9,10,11], {k:v for k,v in env.items() if k!='BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED'}),
    ]:
        try: ingress_case(cpus, supplied)
        except (AssertionError, KeyError): rejected_cpu.append(label)
        else: raise AssertionError(label+' admitted')
    # Execute actual lazy gpu_setup using a metadata-only module, not Torch.
    fake = ModuleType('torch')
    cuda = SimpleNamespace(device_count=lambda:3,
        get_device_properties=lambda d:SimpleNamespace(uuid=UUIDS[d], name='CPU facade', major=12, minor=0),
        mem_get_info=lambda d:(24*2**30,32*2**30), can_device_access_peer=lambda i,j:True)
    fake.cuda = cuda
    saved_torch = sys.modules.get('torch'); saved_os = worker.os
    worker.os = SimpleNamespace(environ={'UNSLOTH_PLACE_NO_PLACEMENT_PARAMS':'1'})
    sys.modules['torch'] = fake
    rejected_gpu = []
    try:
        planner, hardware = worker.gpu_setup()
        assert set(planner['max_memory']) == {0,1,2}
        assert set(planner['max_memory'].values()) == {22*2**30}
        assert planner['activation_reserve_bytes'] == 2*2**30 and len(hardware['P2P_capability']) == 6
        for label, field, value in [
            ('wrong_visible_count','device_count',lambda:6),
            ('wrong_UUID','get_device_properties',lambda d:SimpleNamespace(uuid='foreign',name='CPU facade',major=12,minor=0)),
            ('wrong_SM','get_device_properties',lambda d:SimpleNamespace(uuid=UUIDS[d],name='CPU facade',major=8,minor=9)),
            ('insufficient_reserve','mem_get_info',lambda d:(10*2**30,32*2**30)),
            ('missing_peer','can_device_access_peer',lambda i,j:False),
        ]:
            prior = getattr(cuda, field); setattr(cuda, field, value)
            try:
                try: worker.gpu_setup()
                except AssertionError: rejected_gpu.append(label)
                else: raise AssertionError(label+' admitted')
            finally: setattr(cuda, field, prior)
        synced=[];fake.cuda.synchronize=lambda d:synced.append(d)
        worker.synchronize_devices(fake);assert synced == [0,1,2]
    finally:
        worker.os = saved_os
        if saved_torch is None: sys.modules.pop('torch',None)
        else: sys.modules['torch'] = saved_torch
    default = subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode == 0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls'] == 0
    oldprep = json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v1.json').read_text())
    for path, digest in oldprep['source_sha256'].items(): assert ref(Path(path))['sha256'] == digest
    proof = dict(schema='baseline32k_unsloth_large_GRPO32K_sharded_CPUproof_v2',passed=True,
        worker=ref(WORKER),protected_worker1=ref(OLD),allocation_only_source_inverse_exact=True,
        source_edits=[dict(before=a,after=b) for a,b in changes],unchanged_AST_functions=protected,
        original_packed_native_metadata_checkpoint_reward_update_proof_reused=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v1.json'),
        physical_GPU_indices=[0,1,5],logical_GPU_ordinals=[0,1,2],SM120_required=True,
        actual_CPU_ingress_accepts_exact_dynamic_four_core_assignments=[[8,9,10,11],[0,1,2,3]],CPU_ingress_rejections=rejected_cpu,
        actual_gpu_setup_three_metadata_facade=True,CUDA_only_budget_keys=[0,1,2],reserve_bytes_per_GPU=2*2**30,directed_peer_capability_pairs=6,GPU_setup_rejections=rejected_gpu,
        actual_synchronize_ordinals=[0,1,2],default_off=json.loads(default.stdout),
        tensor_framework_GPU_Docker_model_payload_DSO_AP_queue_network_calls=0,
        existing_environment_mutations=0,synthetic_facades_not_runtime_or_numerical_qualification=True,
        seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep = copy.deepcopy(oldprep)
    prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v2',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        status='CPU_SOURCE_PROVED_THREE_SM120_RUNTIME_HELD',protected_six_GPU_packet=dict(worker=ref(OLD),PREP=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v1.json')),
        hardware='PhysicalGPUs0,1,5 only; threeSM1205090 cards, logicalCUDA0,1,2. Singleprocess CUDA layer placement; concurrent stock GPU2 job means timings are not isolated performance qualification.',
        GPU_UUID_order=UUIDS,physical_GPU_indices=[0,1,5],logical_GPU_ordinals=[0,1,2],GPU6_excluded=True,
        CPU_contract=dict(pool=list(range(26)),threads=4,preferred=[8,9,10,11],actual_assignment_source='launch.json.cpus and exact parent sched_getaffinity',parent_injected_env='BASELINE32K_EXPECTED_CPU_IDS=comma-separated sorted actual assigned CPU IDs',disjoint_queue_assignment_required=True),
        observations=oldprep['observations']+' Actual GPU/load/fit/genuine update remain outcomes. Concurrent rates and thermal/PCIe effects must be labeled; no isolated speed qualification.',
        preparation=dict(CPU=45,max_RAM_GiB=2,framework_GPU_model_payload_DSO_Docker_env_network_AP_Git_calls=0))
    runtime=prep['runtime'];runtime.pop('CPUs',None)
    runtime.update(CPU_pool=list(range(26)),CPU_threads=4,preferred_CPU_ids=[8,9,10,11],worker_seconds=900,
        proposed_consumer_seconds=900,proposed_parent_seconds=980,proposed_queue_seconds=1000,
        required_parent_injected_environment=['BASELINE32K_EXPECTED_CPU_IDS'],root_final_budget_decision_required=True)
    env=runtime['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED='1',
        NVIDIA_VISIBLE_DEVICES=','.join(UUIDS),CUDA_VISIBLE_DEVICES=','.join(UUIDS),
        HF_HOME='/env/receipts/large-sharded-v2-cache/hf',TRITON_CACHE_DIR='/env/receipts/large-sharded-v2-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v2-cache/inductor')
    prep['held_runtime_gates']=[
        'Fresh root admission permits only physical0,1,5 / logical0,1,2 and diagnostic1000s / parent980s / consumer900s. New parent ingress must join actual queue PID/AP/source/UUID/job and four inherited held descriptors (global shared plus three GPU exclusive leases).',
        'Root must verify actual queue-assigned four CPU IDs in0..25 are disjoint, equal launch.json.cpus and parent affinity; pass exact same Docker cpuset and BASELINE32K_EXPECTED_CPU_IDS. Preferred8..11 is not a hard requirement.',
        'Fresh keeper expiry/current boot/owners/lease/source/native metadata2/header/stat/sidecars/disk/RAM/tmpfs/cache/output-permission checks and separately issued large-runtime gate remain required.',
        'Same actual103/TF5.8/full lock/postcompat sources; actual imports, threeSM120 packed kernel/load/device-map/tiedhead and six directed peer-capability checks are first-screen outcomes.',
        'Actual original410packedmodules/noNF4/no persistent dense or CPU fallback; ordinary checkpointing and no weight/activation CPU offload. Real finite LoRA/input-gradient and at least one genuine positive-LR/nonzero signal parameter update required.',
        'Actual combined32768 cap and EOS-inclusive occupancy are distinct; no forced padding. Cache class/shape/32K fit and PCIe wire traffic remain unknown.',
        'Concurrent stock GPU2 baseline is permitted by root scheduling; three-card functional timings do not qualify isolated performance, fullsix MFU, sustained600s, convergence or broad quality.',
    ]
    prep['cache_capacity_scope']=dict(actual_cache_class=None,actual_cache_shapes=None,actual_peak_payload_bytes=None,
        full_history_prediction_bytes_at_G2_L32768=59055800320,rolling_window_prediction_bytes_at_G2_L32768=7046430720,
        formulas='Full: G2*2(K,V)*BF16bytes2*L*(50*KV16*D256+10*KV4*D512). Rolling: G2*2*2*(50*min(L,1024)*16*256+10*L*4*512).',
        prediction_only=True,scope='Original existing returned-token generate seam does not expose internal cache tensors/class when return_dict_in_generate is false; no cache fix or new decode hook. Actual placement/cache policy/transients and short prompts determine fit.')
    sources={**oldprep['source_sha256']}
    for p in [OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v1.json',
              H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v1.py',
              H/'baseline32k-unsloth-large-sharded-independent-source-review-v1.json',
              H/'baseline32k-unsloth103-runtime-gates-v1.json',
              H/'baseline32k-unsloth-large-persistent-runtime-v1.json',
              H/'baseline32k-unsloth-large-package-install-v2.json',
              H/'baseline32k-unsloth-large-TRL028-import-compat-actual-v1.json',
              WORKER,PROOF,Path(__file__).resolve()]:sources[str(p)]=ref(p)['sha256']
    prep['source_sha256']=sources
    prep['created_UTC']=datetime.now(timezone.utc).isoformat()
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))


if __name__ == '__main__':
    main()
