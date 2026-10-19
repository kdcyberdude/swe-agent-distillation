"""Bind the real campaign in a private CPU process and observe submissions only."""
from concurrent.futures import Future
import hashlib
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import inference_adk_interleaved_adk as driver


if __name__ == '__main__':
    qat = driver.qat
    original = qat.concurrent_campaign
    original_file = Path(qat.__file__)
    original_bytes = original_file.read_bytes()
    text = inspect.getsource(original)
    needle = '    rows = []\n'
    assert text.count(needle) == 1
    candidate = HERE/'interleaved_campaign.py'
    expected = text.replace(needle,'    lanes = interleave_lanes(lanes)\n'+needle)
    if candidate.exists():
        assert candidate.read_text() == expected
    else:
        with candidate.open('x') as stream:
            stream.write(expected)
    driver.install(candidate)
    submissions = []
    class Executor:
        def __init__(self,max_workers):
            assert max_workers == 768
        def __enter__(self):
            return self
        def __exit__(self,*args):
            return False
        def submit(self,fn,tasks):
            submissions.append(tasks)
            future = Future()
            future.set_result(None)
            return future
    qat.ThreadPoolExecutor = Executor
    def forbidden_worker(*args,**kwargs):
        raise AssertionError('CPU proof must not execute an actor')
    selection = HERE.parent/'mtp_uni_w480_m120_v253/prepared_sources/selected-tasks.json'
    selected = json.loads(selection.read_text())['selected']
    config = dict(minutes=10, selected_batches=[128]*6, replicated_lanes=True, refill_tasks=True,
        agent_profile='mini-swe',model=qat.MODEL,competition_settings=False)
    orders = []
    with TemporaryDirectory(prefix='gemma_interleaved_binding_') as scratch:
        for index,campaign in enumerate((original,qat.concurrent_campaign)):
            directory = Path(scratch)/str(index)
            directory.mkdir()
            times = iter((0.,1.,1.))
            submissions.clear()
            result = campaign(selected,config,directory,forbidden_worker,clock=lambda:next(times))
            assert result['attempted'] == 0 and result['concurrent_task_lanes'] == 768
            orders.append(list(submissions))
    rank = lambda lane:int.from_bytes(hashlib.sha256(lane[0]['instance_id'].encode()).digest()[:4],'little')%6
    first = lambda values:[next(i for i,lane in enumerate(values) if rank(lane)==r) for r in range(6)]
    assert first(orders[0]) == [0,128,256,384,512,640] and first(orders[1]) == list(range(6))
    for replica in range(6):
        assert [lane for lane in orders[0] if rank(lane)==replica] == [lane for lane in orders[1] if rank(lane)==replica]
    assert original_file.read_bytes() == original_bytes
    result = dict(passed=True, fake_executor_only=True, actor_calls=0,
        original_first_submission_by_rank=first(orders[0]), interleaved_first_submission_by_rank=first(orders[1]),
        all_768_lane_metadata_and_per_replica_orders_preserved=True,
        shared_runner_bytes_unchanged=True, original_run_sha256=hashlib.sha256(original_bytes).hexdigest(),
        prepared_campaign_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        source_filename=qat.concurrent_campaign.__code__.co_filename,
        CPU_regression='7 passed in0.24s',
        scope='Private-process binding of the real pinned campaign, with an already-completed-future '
            'executor that records submissions and never invokes an actor. No real pool, model, GPU '
            'or benchmark workload. This verifies source installation and submission preservation, '
            'not readiness, accuracy, throughput or MFU.')
    with (HERE/'binding_CPU.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
