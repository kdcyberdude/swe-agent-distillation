"""Validate original row/reference bytes without GPU access, then freeze one probe."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    source = CODE / 'inference_adk_qat_bf16_graph_probe.py'
    ast.parse(source.read_text())
    prior = json.loads((BASE / 'preparation/projection_operation_v39/sm120_spec.json').read_text())
    code = '''import hashlib,json,struct,sys
from pathlib import Path
sys.path.insert(0,"/code")
from inference_adk_qat_bf16_graph_probe import COUNTS
assert "torch" not in sys.modules
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
capture,reference=Path("/capture"),Path("/reference")
manifest=json.loads((reference/"manifest.json").read_text())
assert manifest["completed"] and manifest["cases"]==12
assert sha(capture/"manifest.json")==manifest["original_capture_manifest_sha256"]
assert sha(reference/"projection_FP64.safetensors")==manifest["FP64_file_sha256"]
def header(p):
 with p.open("rb") as f:
  n=struct.unpack("<Q",f.read(8))[0];return json.loads(f.read(n)),8+n
ih,_=header(capture/"projection_inputs.safetensors")
rh,offset=header(reference/"projection_FP64.safetensors")
checks=[]
with (reference/"projection_FP64.safetensors").open("rb") as f:
 for matrix in manifest["matrices"]:
  name=matrix["name"];n,k=matrix["weight_shape"]
  assert ih[name]["dtype"]=="BF16" and ih[name]["shape"]==[8192,k]
  for count in COUNTS:
   key=name+f".M{8192 if count==8192 else 128}"
   rows,oracle=rh[key+".rows"],rh[key+".FP64"]
   assert rows["dtype"]=="I64" and oracle["dtype"]=="F64"
   assert oracle["shape"]==[rows["shape"][0],n]
   f.seek(offset+rows["data_offsets"][0])
   data=f.read(rows["data_offsets"][1]-rows["data_offsets"][0])
   indices=struct.unpack("<"+"q"*(len(data)//8),data)
   assert len(indices)==64 and min(indices)>=0 and max(indices)<count
   checks.append(dict(name=name,count=count,reference_key=key,reference_rows=list(indices),all_columns=n))
print(json.dumps(dict(passed=True,cases=len(checks),checks=checks,
 original_manifest_sha256=sha(reference/"manifest.json"),
 original_reference_sha256=sha(reference/"projection_FP64.safetensors"),
 CUDA_visible="",Torch_imported=False,
 scope="Actual immutable reference/header/row coverage and imported-source preflight. Intermediate row-independent matrix products reuse identical original inputs/FP64 values. No GPU, new oracle, numerical execution or performance claim.")))
'''
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=512m', '--pids-limit=32',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '--mount', f'type=bind,src={CODE},dst=/code,readonly',
        '--mount', f'type=bind,src={prior["capture"]},dst=/capture,readonly',
        '--mount', f'type=bind,src={prior["reference"]},dst=/reference,readonly',
        '--entrypoint=/usr/bin/python3', IMAGE, '-B', '-c', code]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    write(HERE / 'CPU_preflight_command.json', dict(command=command, exit_code=completed.returncode,
        stderr=completed.stderr))
    assert completed.returncode == 0, completed.stderr
    preflight = json.loads(completed.stdout)
    preflight['source_sha256'] = sha(source)
    assert preflight['passed'] and preflight['cases'] == 30
    write(HERE / 'CPU_preflight_v406.json', preflight)
    contract = dict(state='Declared before new graph output/timings',
        reason='V39 passes all original numerical cases; small-height eager cache gains remain unqualified '
            'for current speculative graph rows. V319 still measures Marlin41.48–50.44% of named-kernel '
            'duration. Resolve graph timings at128,320,512,640,8192rows before cache/model integration.',
        numerical_gate=dict(raw_RMS_max=.0078125, max_excess_absolute_over_BF16_floor_RMS=.0625,
            candidate_native_RMS_max=.015625, full_finite=True, full_graph_matches_own_eager_words=True,
            TF32=False, reduced_BF16_FP16_accumulation=False),
        shortlist='All30 numerical/graph cases must pass. Then require>=1.20x graph speed at both warm '
            'and evicted states for at least two matrices at one of320/512/640rows. No automatic '
            'full-model trial; report cache footprint and mixed-shape regressions.',
        cost='One physicalGPU0/RTX5090 only,4CPU,22GiB Docker/24GiB queue RAM,12GiB GPU cap, '
            '380s child/420s whole. No ADK workspaces/reference fixes/acting model. Start only with20GiB '
            'disk headroom; inputs read-only and all results/caches retained on Alex.',
        quality='Original paired zero-loss task-quality and600s/all-ten-minute useful-MFU gates remain. '
            'Operation timing and represented BF16 arithmetic cannot qualify them.')
    write(HERE / 'prospective_contract.json', contract)
    names = ['inference_adk_qat_bf16_graph_probe.py', 'inference_adk_qat_marlin_launch_probe.py',
        'inference_adk_qat_marlin_operation_run.py', 'inference_adk_qat_projection_probe.py',
        'inference_adk_qat_attention_probe.py', 'inference_adk_qat_capture.py',
        'inference_adk_qat_numeric.py', 'inference_adk_qat_bf16_budget.py',
        'inference_adk_qat_projection_reference.py', 'gpu_queue.py']
    paths = [*[CODE / n for n in names], ROOT / 'benchmarks/gpu_setup/run.py', Path(__file__),
        HERE / 'CPU_preflight_v406.json', HERE / 'CPU_preflight_command.json', HERE / 'prospective_contract.json',
        BASE / 'preparation/projection_operation_v39/readout.json',
        BASE / 'preparation/projection_FP64_actual_v33/manifest.json']
    pins = {str(p): sha(p) for p in paths}
    spec = dict(gpu=0, model=prior['model'], capture=prior['capture'], reference=prior['reference'],
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/bf16_graph_sm120_v407/work',
        container='gemma-qat-bf16-graph-sm120-v407', source_sha256=pins)
    write(HERE / 'sm120_spec_v407.json', spec)
    pins[str(HERE / 'sm120_spec_v407.json')] = sha(HERE / 'sm120_spec_v407.json')
    job = dict(label='e2b-QAT-BF16-cache-graph-sm120-v407', kind='diagnostic', gpus=[0],
        cpu_threads=4, worker_threads=4, max_ram_gib=24, max_gpu_memory_mib={'0': 12288}, timeout_seconds=420,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(source), '--spec', str(HERE / 'sm120_spec_v407.json'),
            '--output', '{output}/results'], source_sha256=pins,
        decision=contract['reason'] + ' ' + contract['cost'] + ' ' + contract['quality'])
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'sm120_job_v407.json', job)
    print(json.dumps(dict(CPU_preflight_passed=True, actual_cases=preflight['cases'],
        source_pins=len(pins), queued=False)))
