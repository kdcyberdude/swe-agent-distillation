"""Coordinator-only representative Task126/native-control screen.

This executable is prepared but never starts a GPU job or reserves a device.
It requires an admitted queue environment and a pinned real runtime factory.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

from bind_graph import bind
from native_control import native_tile

ALLOWED={'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67':120}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def errors(actual,reference):
    if len(actual)!=len(reference) or not actual or not all(math.isfinite(v) for v in actual+reference):
        raise ValueError('Finite complete original tile output required')
    denominator=math.fsum(v*v for v in reference)
    if not denominator:raise ValueError('Nonzero reference required')
    difference=[a-b for a,b in zip(actual,reference,strict=True)]
    relative=math.sqrt(math.fsum(v*v for v in difference)/denominator)
    max_rms=max(abs(v) for v in difference)/math.sqrt(denominator/len(reference))
    return dict(relative_l2=relative,max_error_over_reference_rms=max_rms,passed=relative<=.01 and max_rms<=.1)


def trace_gate(path):
    with Path(path).open() as stream:rows=list(csv.DictReader(stream))
    tasks=[r for r in rows if r['task_type_id']=='126']
    if len(tasks)!=2 or any(r['task_type_name']!='TASK_GEMMA31B_ORIGINAL_QAT_TILE' or int(r['duration_ns'])<=0 for r in tasks):
        raise ValueError('Require exactly two paired positive-duration actual Task126 trace events')
    return dict(Task126_events=len(tasks),durations_ns=[int(r['duration_ns']) for r in tasks])


def run(spec,output):
    if spec.get('frozen') is not True:raise ValueError('Draft admission spec cannot execute')
    if spec['resources']!={'GPUs':1,'CPU_cores':8,'RAM_bytes':17179869184,'timeout_seconds':300}:raise ValueError('Frozen bounded resource contract changed')
    uuid=spec['GPU_uuid']
    if uuid not in ALLOWED or os.environ.get('CUDA_VISIBLE_DEVICES')!=uuid or os.environ.get('ADK_MPK_ADMITTED')!=spec['queue_label']:
        raise ValueError('Requires primary-admitted specific GPU queue environment; GPU6 excluded')
    for path,digest in spec['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Immutable screen input/source changed')
    directory=Path(spec['tiny_inputs']);manifest=json.loads((directory/'manifest.json').read_text())
    references=json.loads(Path(spec['FP64_audit']).read_text())
    required=[Path(__file__).resolve(),Path(__file__).parent/'native_control.py',Path(__file__).parent/'bind_graph.py',
        directory/'manifest.json',Path(spec['FP64_audit']),Path(spec['runtime_factory_source']),Path(spec['runtime_spec_path']),Path(spec['gate_receipt'])]
    required.extend(directory/r['path'] for tile in manifest['tiles'] for r in tile['files'].values())
    required.append(directory/manifest['activation']['path'])
    if any(spec['source_sha256'].get(str(path))!=sha(path) for path in required):
        raise ValueError('Every actual factory/code/reference/input blob must be an immutable source pin')
    if not references['completed'] or not all(r['BF16_representation_floor_passed'] for r in references['tiles']):
        raise ValueError('Require independently closed original tiny input/reference')
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from runtime_factory_v1.factory import validate_spec,make_runtime
    validated=validate_spec(spec['runtime_spec_path'],spec['runtime_spec_sha256'])
    if validated['role']!='qat-two-tile' or validated['GPU_uuid']!=uuid or validated['queue_label']!=spec['queue_label']:
        raise ValueError('Actual shared factory QAT role/UUID/queue mismatch')
    if Path(validated['output_dir'])!=output or Path(validated['trace_name'])!=output/'task126_trace':
        raise ValueError('Shared factory output/trace binding mismatch')
    output.mkdir(parents=True,exist_ok=False)
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as helpers
    from vllm.scalar_type import scalar_types
    props=torch.cuda.get_device_properties(0)
    if 'GPU-'+str(props.uuid).removeprefix('GPU-')!=uuid or props.major*10+props.minor!=ALLOWED[uuid]:raise ValueError('Actual admitted GPU identity changed')
    def load(record):
        path=directory/record['path']
        if sha(path)!=record['sha256']:raise ValueError('Original tiny blob changed')
        dtype={'BF16':torch.bfloat16,'I32':torch.int32}[record['dtype']]
        return torch.frombuffer(bytearray(path.read_bytes()),dtype=dtype).reshape(record['shape']).clone().cuda()
    x=load(manifest['activation']);tiles=[(load(t['files']['packed']),load(t['files']['scales'])) for t in manifest['tiles']]
    outputs=None  # Actual buffers come from the shared admitted runtime bundle.
    result=dict(completed=False,promoted=False,full_model=False,persistent_model_decoding=False,phases={})
    def retain():(output/'partial.json').write_text(json.dumps(result,indent=2)+'\n')
    def store(phase,values):
        rows=[]
        for i,value in enumerate(values):
            if value.shape!=(1,64) or value.dtype!=torch.bfloat16:raise ValueError('Changed original tile output representation')
            cpu=value.detach().cpu().contiguous();raw=cpu.view(torch.uint8).numpy().tobytes()
            path=output/f'{phase}_tile{i}.bf16';path.write_bytes(raw)
            row=dict(tile=i,sha256=hashlib.sha256(raw).hexdigest(),numerical=errors(cpu.flatten().tolist(),references['tiles'][i]['exact_original_represented_weight_FP64']))
            rows.append(row)
        result['phases'][phase]=rows;retain()
        if not all(r['numerical']['passed'] for r in rows):raise ValueError('Unchanged native/candidate FP64 tile gate failed')
    native=lambda:[native_tile(x,w,s,ops=ops,helpers=helpers,scalar_types=scalar_types) for w,s in tiles]
    runtime=None;bundle=None
    try:
        store('native_before',native())
        stream=torch.cuda.current_stream()
        bundle=make_runtime(spec['runtime_spec_path'],spec['runtime_spec_sha256'],stream,[0],0)
        runtime=bundle.runtime
        outputs=[bundle.outputs[name] for name in ('tile0','tile1')]
        if type(runtime).__module__!='mirage.mpk.persistent_kernel' or runtime.profiler_tensor is None:
            raise ValueError('Require actual profiling-enabled MPK runtime, no substitute executor')
        expected_trace=output/'task126_trace'
        if Path(runtime.trace_name)!=expected_trace:raise ValueError('Bind trace to this private output directory')
        bind(runtime,x,tiles,outputs);runtime.compile(output_dir=str(output/'mpk_generated'))
        bundle.prepare_trace(str(expected_trace));bundle.run_onepass();store('persistent_candidate',outputs)
        result['trace']=trace_gate(str(expected_trace)+'.csv');retain()
        store('native_after',native())
        for i in range(2):
            hashes={result['phases'][phase][i]['sha256'] for phase in ('native_before','persistent_candidate','native_after')}
            if len(hashes)!=1:raise ValueError('Frozen original BF16 bits differ; reject this representative tile')
        result.update(completed=True,operation_screen_passed=True,
            scope='Two original M1N64K128 partial-projection tiles, actual Task126 persistent execution trace and unchanged native/FP64/bit gates only. No full projection, model decode, quality or performance claim.')
        (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as error:
        result['failure']={'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        retain()
        if runtime is not None:runtime.finalize()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-spec-sha256',required=True)
    a=p.parse_args()
    if sha(a.spec)!=a.expected_spec_sha256:raise ValueError('Immutable admitted screen spec SHA mismatch')
    run(json.loads(a.spec.read_text()),a.output)
