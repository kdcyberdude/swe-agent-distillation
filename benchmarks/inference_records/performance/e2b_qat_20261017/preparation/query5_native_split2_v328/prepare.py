"""Prepare two bounded operation diagnostics after the actual four new CPU controls."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
CODE=ROOT/'benchmarks/training_perf'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    regression=HERE/'CPU_regression.json'
    cpu=json.loads(regression.read_text())
    assert cpu['final_passed'] and cpu['tests']==4
    assert sha(CODE/'inference_adk_qat_query5_segments.py')==cpu['helper_sha256']
    assert sha(CODE/'test_inference_adk_qat_query5_segments.py')==cpu['test_sha256']
    native=BASE/'preparation/kv_lossless_attention_v145/native_unified_attention.py'
    ast.parse((CODE/'inference_adk_qat_query5_segments_probe.py').read_text())
    contract=dict(scope='Operation only; no serving or task accuracy/MFU qualification.',
        hypothesis='Native global five-query groups use BLOCK_M16/two queries per KV block. Test BLOCK_M32/four queries and four warps, retaining native2D/FP32 arithmetic. This differs from V123/124 split-KV candidates.',
        inputs='Original31485-token controlled-retrieval QAT post-norm/RoPE BF16 Q/K/V, physically separate KV pages; not an ADK actor capture.',
        candidate='Exact pinned native kernel and reductions, two invertible host selection guards. Select only max_query==5/global512. q1/2/3/4,local and longer queries keep original host settings.',
        cases='Four native guard controls, near32K64/80/128-context q5, mixed ragged causal/page boundaries and finite negative-score control; nine total. Unused page slots contain NaNs.',
        numeric=dict(normalized_RMS=.0078125,max_excess_over_reference_RMS=.0625,candidate_native_normalized_RMS=.015625),
        timing='Only after each numerical gate:10 alternating warm/256MiB-evicted eager/graph calls, identical scratch allocation. Bit equality descriptive. Preserve all partial outcomes; no gate changes.',
        cost='Each physicalGPU0/2:4CPU/22GiB Docker/24GiB queue/380s child/420s whole job. No GPU6. Existing owners/leases take precedence.',
        decision='Actual native MTP4 V291 has hundreds of target slots in five-query decode groups. The existing M32 policy excludes these. Existing operation results cannot establish this new2D tile on either architecture; one bounded operation check is cheaper than a serving trial.')
    contract.update(
        hypothesis='Native M32 five-query2D leaves only two useful query tiles per context. Test two native KV segments to expose more independent work without a CPU metadata planner.',
        candidate='Original source-pinned native unified kernel and FP32 segment reducer. Only global512/max_query5 uses M32/four warps/native3D/two segments/32-key tile. FP32 reduction grouping changes and is checked against the same original FP64 oracle. q1/2/3/4,local and longer queries preserve original host settings. Guard original FP32 scratch capacity before launch.',
        decision='One bounded operation after four new CPU regressions. Retained V315 proves the five-query represented-input workload and shows a4090 tile regression; it does not test native split2. V327 source inspection proves existing native query-token indexing and per-token segment reduction; no kernel body change or CPU planner. V261 loaded attention attribution and fresh actual MTP4 counters justify this cheap operation; V319 corrected trace audit is pending, not claimed positive. This is separate from old single-query segment16/4/8/32 screens. No serving/accuracy/MFU promotion from operations.')
    write(HERE/'prospective_contract_ready.json',contract)
    names=['inference_adk_qat_query5_segments.py','test_inference_adk_qat_query5_segments.py',
        'inference_adk_qat_query5_tile.py','test_inference_adk_qat_query5_tile.py',
        'inference_adk_qat_query5_segments_probe.py','inference_adk_qat_prefill_reuse.py',
        'inference_adk_qat_decode_probe.py','inference_adk_qat_attention_probe.py',
        'inference_adk_qat_attention_numeric.py','inference_adk_qat_bf16_budget.py',
        'inference_adk_qat_numeric.py','gpu_queue.py']
    controls=[native,regression,HERE/'prospective_contract_ready.json',Path(__file__),HERE/'preparer_correction.json',
        BASE/'runs_full_attention_capture_v77/manifest.json',
        BASE/'runs_full_prefix_FP64_v79/worker/represented_BF16/audit.json',
        BASE/'preparation/mtp4_mem95_uni_w480_m120_v291/graph_shape_readout_v307.json',
        BASE/'preparation/query5_M32_v315/closed_audit_v316.json',
        BASE/'preparation/query5_3D_source_v327/probe_derivation.json',
        BASE/'preparation/query5_3D_source_v327/source_manifest.json']
    pins={str(p):sha(p) for p in [*[CODE/name for name in names],*controls]}
    sys.path.insert(0,str(CODE))
    from gpu_queue import UUIDS,validate
    from inference_adk_qat_attention_probe import run
    argv=[];jobs=[]
    fixture_root=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query5_native_split2_argv_CPU_v328')
    fixture_root.mkdir(exist_ok=False)
    for arch,gpu in (('sm120',0),('sm89',2)):
        old=json.loads((BASE/f'preparation/short_global_3d_v123/{arch}_spec.json').read_text())
        spec={key:old[key] for key in ('gpu','capture','reference')}
        assert spec['gpu']==gpu
        external=[Path(spec['capture'])/'manifest.json',Path(spec['reference'])/'audit.json']
        spec.update(work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_query5_native_split2_v328/{arch}_work',
            container=f'gemma-qat-query5-native-split2-{arch}-v328',
            source_sha256=pins|{str(p):sha(p) for p in external})
        fixture=copy.deepcopy(spec)
        fixture.update(work=str(fixture_root/arch/'work'),container=f'CPU-fixture-query5-{arch}-v328')
        def fake_run(command,**kwargs):
            if command[:2]==['docker','run']:
                output=Path(fixture['work'])/'results';output.mkdir()
                write(output/'results.json',dict(passed=True,GPU_UUID=UUIDS[gpu],CPU_FIXTURE_ONLY=True))
                argv.append(command)
            return type('Completed',(),dict(returncode=0))()
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=UUIDS[gpu]),patch('subprocess.run',side_effect=fake_run):
            run(fixture,fixture_root/arch/'controller',worker_script='inference_adk_qat_query5_segments_probe.py')
        command=argv[-1]
        assert command[command.index('--gpus')+1]=='device='+UUIDS[gpu]
        assert command[command.index('--cpus')+1]=='4' and command[command.index('--memory')+1]=='22g'
        assert '/code/inference_adk_qat_query5_segments_probe.py' in command
        assert any(str(x)==f"type=bind,src={spec['capture']},dst=/capture,readonly" for x in command)
        write(HERE/f'{arch}_spec.json',spec)
        job=dict(label=f'adk-e2b-qat-query5-native-split2-{arch}-20261019-v328',kind='diagnostic',gpus=[gpu],
            cpu_threads=4,worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_query5_segments_probe.py'),
                '--spec',str(HERE/f'{arch}_spec.json'),'--output','{output}'],
            source_sha256=pins|{str(HERE/f'{arch}_spec.json'):sha(HERE/f'{arch}_spec.json')},
            decision=contract['decision']+' '+contract['cost']+' '+contract['timing'])
        jobs.append((arch,job))
    write(HERE/'argv_CPU.json',dict(passed=True,actual_controller_replayed=True,Docker_execution_mocked=True,
        native_calls=0,GPU_calls=0,commands=argv,fixture_root=str(fixture_root),
        source_sha256={str(CODE/name):sha(CODE/name) for name in names},
        scope='Actual unchanged controller/source checks and real command construction on both UUID paths; Docker subprocess and synthetic successful result are explicit CPU fixtures. No container/GPU/model arithmetic or performance qualification.'))
    for arch,job in jobs:
        job['source_sha256'][str(HERE/'argv_CPU.json')]=sha(HERE/'argv_CPU.json')
        validate(job)
        write(HERE/f'{arch}_job.json',job)
    print(json.dumps(dict(prepared=True,CPU_tests=4,argv_paths=2,enqueued=False,source_pins=len(pins)+2)))
