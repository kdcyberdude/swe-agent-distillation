"""Default-off matched dK/dV screen on actual native BF16 fixtures, GPU2 only."""
import argparse
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType
import uuid

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-op-'
PREP = HERE / (PREFIX + 'numerical-PREP-v1.json')
AP = HERE / (PREFIX + 'numerical-admitted-v1.json')
ENTRY = Path(__file__).resolve()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


native = load(HERE / 'baseline32k-large-sft-sustained-worker-v1.py', 'numerical_original_guards')
operation = load(HERE / (PREFIX + 'contraction-v1.py'), 'numerical_frozen_contraction')
ROOT, require, read, write, sha = native.ROOT, native.require, native.read, native.write, native.sha
EXECUTION = dict(reserved_gpus=list(range(6)), active_compute_physical_gpu=2,
    worker_seconds=90, controller_seconds=110, queue_seconds=120, cpu_threads=4,
    host_RAM_bytes=8*2**30, GPU_peak_reserved_bytes=4*2**30,
    output_reserve_bytes=32*2**20, incoming_finite_and_nonzero_required=True,
    CUBLAS_WORKSPACE_CONFIG=':4096:8', allocator='default',
    actual_instruction_evidence=None, numerical_qualified=False)


def validate_record(row):
    require(row['actual_original_VJP'] is True and row['total_tokens'] == 32212
        and row['layer_idx'] == 59 and row['query_head_range'] == [24,32] and row['KV_head'] == 3
        and row['query_scale'] == 1 and row['window'] is None and row['groups'] == 8
        and row['dim'] == 512 and row['key_start'] == 0 and row['key_end'] == row['query_end'],
        'Unchanged actual global G8/D512 native incoming VJP')
    expected = {'full256': (31744,32000), 'tail': (32000,32212)}
    require(row['label'] in expected and (row['query_start'], row['query_end']) == expected[row['label']],
        'Final natural full tile and masked tail from the same original VJP')
    require(set(row['tensors']) == {'ds_high','ds_low','p_high','p_low','q','incoming'}
        and row['incoming_provenance'].startswith('Original real masked-loss warmup backward before Adam;'),
        'Six represented operands and actual incoming provenance')
    for name, item in row['tensors'].items():
        shape = [8, row['query_end']-row['query_start'], 512 if name in ('q','incoming') else row['key_end']]
        digest = item['sha256']
        require(item['shape'] == shape and item['bytes'] == 2*math.prod(shape)
            and item['dtype'] == 'BF16' and item['byte_order'] == 'little'
            and item['GPU_repacking'] is False and len(item['original_strides']) == 3
            and all(type(s) is int and s > 0 for s in item['original_strides'])
            and isinstance(digest,str) and len(digest) == 64
            and all(c in '0123456789abcdef' for c in digest), 'Exact represented operand: '+name)
    return row


def validate_plan(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Explicit original root admission; held PREP does not execute')
    require(set(plan) == set(prep) | {'root_admission'}
        and all(plan[k] == v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact fixture/source/current-checkpoint/policy/resources')
    require(plan['reserved_gpus'] == list(range(6)) and plan['active_compute_physical_gpu'] == 2
        and plan['physical6_excluded'] is True and len(set(plan['GPU_UUIDs'])) == 6
        and len(plan['GPU_UUIDs']) == 6 and plan['execution'] == EXECUTION
        and plan['timeout_seconds'] == 120 and plan['policy'] == operation.POLICY
        and plan['cost'] == operation.LIMITS, 'Fixed same-architecture bounded contraction scope')
    admission = plan['root_admission']
    require(set(admission) == {'review','attempt_id','admitted'} and admission['admitted'] is True
        and uuid.UUID(hex=admission['attempt_id']).hex == admission['attempt_id'], 'Original root review/attempt')
    require(len(plan['fixture_records']) == 2
        and {validate_record(r)['label'] for r in plan['fixture_records']} == {'full256','tail'},
        'Both actual retained native cases')
    manifest = Path(plan['fixture_manifest']['path'])
    expected = {item['path']:item['sha256'] for row in plan['fixture_records'] for item in row['tensors'].values()}
    size = sum(item['bytes'] for row in plan['fixture_records'] for item in row['tensors'].values())
    require(len(expected) == 12 and expected == plan['fixture_payload_sha256']
        and set(expected) == set(plan['fixture_stable_stat'])
        and 0 < size == plan['payload_bytes'] <= 2**30
        and all(Path(p).is_absolute() and Path(p).parent == manifest.parent for p in expected),
        'Exact twelve captured payload identities and combined one-GiB bound')
    return plan


def admission(path):
    namespace = dict(native.admission.__globals__, AP=AP, PREP=PREP, validate_plan=validate_plan)
    return FunctionType(native.admission.__code__, namespace, 'original_admission')(path)


def queue_sources(plan):
    namespace = dict(native.queue_sources.__globals__, AP=AP, PREP=PREP)
    return FunctionType(native.queue_sources.__code__, namespace, 'original_queue_sources')(plan)


def stable_stat(path):
    s = path.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def read_operand(item, plan):
    path = Path(item['path'])
    require(not path.is_symlink() and stable_stat(path) == plan['fixture_stable_stat'][str(path)],
        'Unchanged retained operand before bounded one-pass loading')
    with path.open('rb') as handle:
        data = bytearray(handle.read(item['bytes']+1))
    require(len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
        and stable_stat(path) == plan['fixture_stable_stat'][str(path)], 'Actual captured BF16 bytes')
    return data


def identity_gate(plan, output, launch, root_launch, job, pid, parent, argv, boot):
    require(root_launch['pid'] == launch['controller_pid'] == parent and launch['pid'] == pid
        and launch['command'] == argv and launch['plan_sha256'] == sha(AP)
        and root_launch['job_sha256'] == sha(output.parent/'job.json')
        and root_launch['source_sha256'] == job['source_sha256'] == queue_sources(plan)
        and root_launch['uuids'] == plan['GPU_UUIDs']
        and root_launch['gpus'] == job['gpus'] == list(range(6))
        and job['label'] == plan['job_label'] and root_launch['boot_id'] == boot,
        'Actual seven-FD queued controller/direct child PID/argv/source identity')


def run(plan, output):
    require(sys.byteorder == 'little' and os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU_UUIDs'][2]
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == EXECUTION['CUBLAS_WORKSPACE_CONFIG']
        and not os.environ.get('PYTORCH_ALLOC_CONF') and not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
        'Single original AD102 GPU2 fixture architecture; little-endian BF16')
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('90s numerical worker deadline')))
    signal.alarm(EXECUTION['worker_seconds'])
    sys.path[:0] = [str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    descriptors = base.inherited_leases(base.LAB, plan['GPU_UUIDs'])
    require(len(descriptors) == 7, 'Original labSH plus all6UUID EX inherited descriptors')
    launch_path = output/'worker.launch.json'; deadline = time.monotonic()+2
    while not launch_path.exists():
        require(time.monotonic()<deadline, 'Bounded real child-launch publication'); time.sleep(.005)
    identity_gate(plan,output,read(launch_path),read(output.parent/'launch.json'),read(output.parent/'job.json'),
        os.getpid(),os.getppid(),[x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0')[:-1]],
        Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    witness = plan['fixture_manifest']; manifest = read(witness['path'])
    require(sha(witness['path']) == witness['sha256'] and manifest['records'] == plan['fixture_records']
        and manifest['checkpoint_identity'] == plan['checkpoint_identity']
        and manifest['root_attempt'] == plan['capture_root_admission']['attempt_id'], 'Earned capture manifest join')
    # Native dependencies are imported only after actual queue/source/fixture ingress.
    import torch
    require(Path(torch.__file__).resolve() == ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/__init__.py'
        and torch.cuda.device_count() == 1
        and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-') == plan['GPU_UUIDs'][2].lower().removeprefix('gpu-')
        and torch.cuda.get_device_capability(0) == (8,9), 'Pinned actual native Torch / AD102 UUID')
    torch.cuda.set_device(0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(EXECUTION['GPU_peak_reserved_bytes']/torch.cuda.get_device_properties(0).total_memory,0)
    prior = [torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]
    began = time.monotonic(); results=[]
    receipt = dict(passed=False,root_attempt=plan['root_admission']['attempt_id'],PID=os.getpid(),
        GPU_UUID=plan['GPU_UUIDs'][2],physical_gpu=2,SM=[8,9],fixture_manifest=witness,
        scope='Original packed global dK/dV contraction only; full/tail from one real native warmup VJP',
        inherited_lease_descriptors=descriptors,execution=EXECUTION,policy=operation.POLICY,
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
        whole_attention_FW_VJP_qualified=False,useful_MFU=None,actual_tensor_core_instructions=None)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True,warn_only=False)
        for row in sorted(plan['fixture_records'],key=lambda r:r['query_start']):
            operands={};statistics={}
            for name,item in row['tensors'].items():
                data=read_operand(item,plan)
                tensor=torch.frombuffer(data,dtype=torch.bfloat16).reshape(item['shape']).to('cuda',non_blocking=False)
                del data
                require(bool(torch.isfinite(tensor).all().item()), 'Nonfinite actual operand: '+name)
                norm=float(tensor.float().norm().item())
                require(math.isfinite(norm), 'Finite represented operand norm')
                statistics[name]=dict(norm_FP32=norm,nonzero=bool(torch.count_nonzero(tensor).item()))
                operands[name]=tensor
                require(torch.cuda.memory_reserved()<=EXECUTION['GPU_peak_reserved_bytes'], 'Four-GiB input allocation cap')
            require(statistics['incoming']['nonzero'] and statistics['incoming']['norm_FP32']>0
                and statistics['q']['nonzero'] and statistics['ds_high']['nonzero'],
                'Actual nonzero incoming/q/dS required for a meaningful gradient screen')
            result=operation.run(torch,*(operands[n] for n in ('ds_high','ds_low','p_high','p_low','q','incoming')),
                fixture_record=row,enabled=True)
            result['actual_operand_statistics']=statistics
            result_path=output/(row['label']+'.result.json');write(result_path,result)
            results.append(dict(label=row['label'],status=result['status'],path=str(result_path),sha256=sha(result_path),
                incoming_norm_FP32=statistics['incoming']['norm_FP32'],peak_reserved_bytes=result['peak_reserved_bytes']))
            del operands,result,tensor
            torch.cuda.empty_cache()
        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=all(
            r['status'] in ('provisional_contraction_screen_pass','stop_clearly_slower') for r in results),
            native_Torch_version=str(torch.__version__),native_CUDA_version=torch.version.cuda)
    except BaseException as error:
        receipt['error']=type(error).__name__+': '+str(error); raise
    finally:
        try:
            torch.cuda.synchronize()
        except BaseException as error:
            receipt.update(passed=False,cleanup_error=type(error).__name__+': '+str(error));raise
        finally:
            torch.use_deterministic_algorithms(prior[0],warn_only=prior[1])
            torch.backends.cuda.matmul.allow_tf32=prior[2]
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prior[3]
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=prior[4]
            receipt.update(seconds=time.monotonic()-began,completed_cases=results)
            write(output/'worker.result.json',receipt)
    signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}');return
    require(args.output is not None,'Actual root queued output')
    run(admission(args.plan),args.output.resolve())


if __name__=='__main__':main()
