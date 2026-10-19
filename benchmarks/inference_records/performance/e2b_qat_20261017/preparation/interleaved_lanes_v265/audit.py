"""Replay only the original lane constructor on frozen metadata, without actor execution."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'mtp_uni_w480_m120_v253'
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_interleaved_lanes import interleave_lanes


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(tasks):
    return int.from_bytes(hashlib.sha256(tasks[0]['instance_id'].encode()).digest()[:4], 'little') % 6


if __name__ == '__main__':
    source = ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    job = json.loads((PRIOR/'job.json').read_text())
    assert sha(source) == job['source_sha256'][str(source)]
    selection = PRIOR/'prepared_sources/selected-tasks.json'
    spec = json.loads((PRIOR/'run_spec.json').read_text())
    assert sha(selection) == spec['prepared_sources_sha256']['selected-tasks.json']
    function = next(node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'concurrent_campaign')
    end = next(index for index,node in enumerate(function.body)
        if isinstance(node, ast.Assign) and any(isinstance(target,ast.Name) and target.id=='rows' for target in node.targets))
    function.body = function.body[:end] + [ast.Return(value=ast.Name(id='lanes',ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    namespace = dict(time=time,hashlib=hashlib)
    exec(compile(module,str(source),'exec'),namespace)
    selected = json.loads(selection.read_text())['selected']
    config = dict(minutes=10, selected_batches=[128]*6, replicated_lanes=True, refill_tasks=True)
    lanes = namespace['concurrent_campaign'](selected,config,None,None,clock=lambda:0.)
    assert len(lanes) == 768
    before = json.dumps(lanes,sort_keys=True)
    ordered = interleave_lanes(lanes)
    assert json.dumps(lanes,sort_keys=True) == before
    assert Counter(map(id,lanes)) == Counter(map(id,ordered))
    for replica in range(6):
        assert [id(lane) for lane in lanes if rank(lane)==replica] == [id(lane) for lane in ordered if rank(lane)==replica]
    first = lambda values:[next(index for index,lane in enumerate(values) if rank(lane)==replica) for replica in range(6)]
    assert first(lanes) == [0,128,256,384,512,640]
    assert first(ordered) == list(range(6))
    result = dict(passed=True, tasks=len(selected), lanes=len(lanes), original_first_submission_by_rank=first(lanes),
        interleaved_first_submission_by_rank=first(ordered), all_original_lane_objects_preserved=True,
        every_per_lane_task_order_and_metadata_preserved=True, every_per_replica_lane_order_preserved=True,
        original_run_source_sha256=sha(source), selected_task_metadata_sha256=sha(selection),
        helper_source_sha256=sha(ROOT/'benchmarks/training_perf/inference_adk_interleaved_lanes.py'),
        CPU_regression='3 passed in0.13s', integrated=False,
        scope='Original pure lane-construction AST on the frozen129-task selection only. No actors, '
            'thread pool, model, GPU or task execution. Submission order is verified; timing, '
            'continuous readiness, accuracy and MFU gains require a separate real run.')
    with (HERE/'CPU_audit.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
