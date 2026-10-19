"""Compare the CPU-only lane ordering with the retained V125 experiment."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_interleaved_lanes import interleave_lanes


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def construct(source, selected):
    function = next(node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'concurrent_campaign')
    end = next(index for index, node in enumerate(function.body)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'rows'
            for target in node.targets))
    function.body = function.body[:end] + [ast.Return(value=ast.Name(id='lanes', ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(time=time, hashlib=hashlib)
    exec(compile(module, str(source), 'exec'), namespace)
    config = dict(minutes=10, selected_batches=[128]*6, replicated_lanes=True, refill_tasks=True)
    return namespace['concurrent_campaign'](selected, config, None, None, clock=lambda: 0.)


if __name__ == '__main__':
    prep = BASE/'preparation/spec_mmap_interleaved_setup8_b128_w240_m120_v125'
    job = json.loads((prep/'job.json').read_text())
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
    source = ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    archived = queue/'sources'/job['source_sha256'][str(source)]
    assert sha(archived) == job['source_sha256'][str(source)]
    proof = json.loads((HERE/'binding_CPU.json').read_text())
    assert sha(source) == proof['original_run_sha256']
    selection = BASE/'preparation/mtp_uni_w480_m120_v253/prepared_sources/selected-tasks.json'
    selected = json.loads(selection.read_text())['selected']
    old = construct(archived, selected)
    candidate = interleave_lanes(construct(source, selected))
    assert len(old) == len(candidate) == 768 and old == candidate
    metrics = {}
    for version, folder in [('120', 'spec_mmap_local2d_setup8_b128_w240_m120_v120'),
                            ('125', prep.name)]:
        result = json.loads((BASE/'preparation'/folder/'closed_audit.json').read_text())
        if isinstance(result, list):
            assert len(result) == 1
            result = result[0]
        metrics[version] = result['metrics']
    assert metrics['125']['observed_step_MFU_pct_lower'] < metrics['120']['observed_step_MFU_pct_lower']
    result = dict(passed=True, exact_lane_metadata_and_submission_order_equal=True, lanes=768,
        original_source_sha256=sha(source), archived_V125_source_sha256=sha(archived),
        selected_task_metadata_sha256=sha(selection), prior_metrics=metrics,
        evidence_sha256={str(path): sha(path) for path in (Path(__file__), HERE/'binding_CPU.json',
            prep/'job.json', prep/'closed_audit.json', HERE.parent/'interleaved_not_promoted_v125.json')},
        new_GPU_job_prepared=False, new_GPU_job_queued=False,
        decision='Reuse the retained negative V125 screen. Do not schedule the equivalent V265 '
            'submission order without new profile evidence that justifies revisiting it.',
        limitation='CPU metadata/order equivalence only. V125 used earlier non-MTP execution and '
            '240s warmup; current V253 uses MTP2 and480s. Dynamic trajectories differ, so the '
            'old result neither proves a causal order penalty nor predicts current MTP performance. '
            'This audit runs no actor, GPU, model or thread pool.')
    with (HERE/'historical_reuse.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
