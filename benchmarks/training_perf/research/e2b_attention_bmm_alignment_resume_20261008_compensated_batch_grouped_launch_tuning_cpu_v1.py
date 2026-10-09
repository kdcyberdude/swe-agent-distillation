"""Default-off CPU source audit and independent retained BF16 byte regression."""
import argparse
import ast
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_launch_tuning_readout_v1 as reader

original,HERE,ROOT = reader.original,reader.HERE,reader.ROOT
PREFIX = reader.worker.PREFIX+'CPU-'
PREP = HERE/(PREFIX+'preparation-v1.json')


def plan_contract(prep,plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False and prep['actual_GPU_inputs'] is None
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission'},'Explicit root CPU/source/resource admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256','actual_GPU_inputs'):
            original.require(plan[key] == value,'Protected CPU audit contract: '+key)
    original.require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'No prepared CPU source omitted')
    inputs = plan['actual_GPU_inputs']
    original.require(isinstance(inputs,dict) and set(inputs) == {'GPU_plan','GPU_manifest','receipt','launch','operation_result','compiled_metadata','retained_outputs','compiled_binaries'},'Exact actual closed GPU bindings required')
    for key in ('GPU_plan','GPU_manifest','receipt','launch','operation_result','compiled_metadata'):
        link = inputs[key]
        original.require(set(link) == {'path','sha256'} and link['path'] == prep['expected_actual_paths'][key]
            and plan['source_sha256'].get(link['path']) == link['sha256'],'Exact actual GPU input pin')
    for records in (inputs['retained_outputs'],inputs['compiled_binaries']):
        original.require(isinstance(records,dict),'Typed actual retained artifact bindings')
        for link in records.values():
            original.require(set(link) == {'path','sha256'} and Path(link['path']).is_relative_to(reader.JOB/'worker')
                and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned actual generated artifact')
    link = plan['root_source_admission']
    original.require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned root CPU review')


def payload_offset(stream):
    original.require(stream.read(8) == b'\x93NUMPY\x01\x00','Saved uint16 NPY version1')
    size = int.from_bytes(stream.read(2),'little')
    original.require(0 < size <= 65536,'Bounded binary-array header')
    header = ast.literal_eval(stream.read(size).decode().strip())
    original.require(header == dict(descr='<u2',fortran_order=False,shape=(8,7437,512)),'Exact actual8 head BF16 bit array')
    return stream.tell()


def chunk_differences(actual,expected,head,first_element,witnesses):
    original.require(len(actual) == len(expected) and len(actual)%2 == 0 and sys.byteorder == 'little','Complete little-endian BF16 bit chunk')
    if actual == expected:return 0
    count = 0
    for index,(a,b) in enumerate(zip(memoryview(actual).cast('H'),memoryview(expected).cast('H'))):
        if a != b:
            count += 1
            if len(witnesses) < 32:
                flat = first_element+index
                witnesses.append(dict(head=head,row=flat//512,column=flat%512,actual_BF16_bits=a,expected_BF16_bits=b))
    return count


def compare_retained(path,golden):
    counts,witnesses = [],[]
    with Path(path).open('rb') as actual,Path(golden).open('rb') as expected:
        for stream in (actual,expected):
            offset = payload_offset(stream)
            original.require(Path(stream.name).stat().st_size == offset+2*8*7437*512,'Complete exact actual output payload')
        for head in range(8):
            count,element = 0,0
            while element < 7437*512:
                size = min(512*1024,2*(7437*512-element))
                a,b = actual.read(size),expected.read(size)
                original.require(len(a) == len(b) == size,'Complete bounded head chunk')
                count += chunk_differences(a,b,head,element,witnesses)
                element += size//2
            counts.append(count)
        original.require(not actual.read(1) and not expected.read(1),'No unbound trailing array payload')
    return dict(all_actual_heads=list(range(8)),per_head_mismatches=counts,total_mismatches=sum(counts),
        exact_BF16_bytes=sum(counts) == 0,first32_mismatch_coordinates=witnesses)


def run(plan_path,output):
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('Launch tuning CPU audit120s')))
    signal.setitimer(signal.ITIMER_REAL,120)
    plan = original.read(plan_path)
    plan_contract(original.read(PREP),plan)
    original.require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One queue-assigned CPU/math1/emptyCUDA')
    executable = plan['executable']
    original.require(Path(sys.executable).resolve() == Path(executable['path']).resolve()
        and original.sha(executable['path']) == executable['sha256'],'Pinned existing executable')
    for path,digest in plan['source_sha256'].items():original.require(original.sha(path) == digest,'Frozen CPU source/actual input')
    receipt = original.read(plan['actual_GPU_inputs']['receipt']['path'])
    runtime = original.read(plan['actual_GPU_inputs']['operation_result']['path'])
    original.require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
        and runtime['completed'] is True and runtime['error'] is None,'Actual successful closure before CPU audit')
    original.require(not output.exists(),'Fresh CPU output required')
    output.mkdir()
    original.write(output/'executed-plan.json',plan)
    inventory = reader.worker.base.prior.prior.capture.guard_owned_modules(plan)
    error = None
    try:
        reader.assess(output/'source-bound-readout-result.json')
        result = original.read(output/'source-bound-readout-result.json')
        row = result['cases'][0]
        retained = row['retained_faster_provisional_BF16_outputs']
        expected_links = {arm:dict(path=r['path'],sha256=r['sha256']) for arm,r in retained.items()}
        original.require(expected_links == plan['actual_GPU_inputs']['retained_outputs'],'Every actual retained faster candidate pinned')
        golden = row['reused_BF16_outputs']['batched_hybrid']
        independent = {}
        for arm,record in retained.items():
            regression = compare_retained(record['path'],golden['path'])
            reported = row['exact_output_regression'][arm]
            original.require(all(regression[key] == reported[key] for key in regression),'Independent saved-array bytes/counts/witnesses match actual GPU result')
            independent[arm] = regression
        result.update(status='ACTUAL_DQ_LAUNCH_CPU_SOURCE_AND_RETAINED_BYTE_AUDIT_PASS',
            independent_retained_output_byte_regressions=independent,
            independent_retained_actual8_arrays_compared=True,independent_comparison_chunk_cap_bytes=512*1024,
            other_variant_and_control_byte_regressions='Source-audited GPU reported results; their fresh arrays were not retained.',
            independent_full_array_recomputation_for_all_six_and_controls=False,
            changed_output_strict_F64_accuracy_still_pending=sorted(retained),new_F64_contractions=0,F64_array_reads=0,
            no_automatic_rejection_on_byte_change=True,CPU_owned_source_inventory=inventory)
        original.write(output/'readout-result.json',result)
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        original.write(output/'CPU-worker-receipt.json',dict(completed=error is None,error=error,
            CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',math_threads=1,
            AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,
            worker_sha256=original.sha(__file__),plan_sha256=original.sha(plan_path),
            owned_source_inventory_before=inventory,owned_source_inventory_after=reader.worker.base.prior.prior.capture.guard_owned_modules(plan),
            framework_imports=any(n in sys.modules for n in ('torch','numpy','triton')),GPU_calls=0,new_F64_contractions=0))
        original.require(hwm <= 300*2**20 and time.monotonic()-began <= 120
            and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded stdlib CPU audit only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact admitted CPU plan/fresh output required')
        run(args.plan,args.output)
