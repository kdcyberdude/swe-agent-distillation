"""Replay the unchanged context guard using retained numeric evidence only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
    job=read(PREP/'job.json');directory=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
    receipt=read(directory/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
    run=Path(read(directory/'worker/campaign_location.json')['directory']);window=read(run/'performance/window.json')
    errors=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()
            if json.loads(line).get('status')=='error']
    assert len(errors)==1
    error=errors[0];assert error['instance_id']=='rich_3468' and error['task_number']==40
    assert read(ROOT/'benchmarks/task_ids.json')[39]=='rich_3468'
    attempt=Path(error['episode_directory']);events=[json.loads(line) for line in (attempt/'compaction_monitor.jsonl').read_text().splitlines()]
    assert len(events)==1 and events[0]['type']=='context_failure';event=events[0]
    assert event['prompt_tokens']==32275 and event['attempted_threshold']==14000 and event['next_threshold']==13000
    assert window['start_monotonic']<=event['monotonic_ns']/1e9<=window['end_monotonic']
    assert error['official_result']['error_message']=='Sandbox execution error: Actor prompt leaves insufficient room inside the context ceiling'
    source=PREP/'prepared_sources/context_monitor.py'
    assert sha(source)==read(PREP/'run_spec.json')['prepared_sources_sha256']['context_monitor.py']
    tree=ast.parse(source.read_text());methods=[node for node in ast.walk(tree)
        if isinstance(node,ast.FunctionDef) and node.name in ('preflight','failure')]
    assert len(methods)==2
    class GuardError(RuntimeError):
        pass
    namespace=dict(SUMMARY=SimpleNamespace(get=lambda:None),SummaryContextError=GuardError)
    exec(compile(ast.Module(body=methods,type_ignores=[]),'<unchanged-frozen-context-guard>','exec'),namespace)
    cases=[]
    for prompt,expected in [(1,False),(32000,False),(32001,True),(32275,True)]:
        state=dict(threshold=14000,backoffs=0,successes_since_backoff=0);recorded=[]
        def update(function):
            function(state);return dict(state)
        obj=SimpleNamespace(context_length=32768,applied_threshold=14000,state=update,
            record=lambda **row:recorded.append(row))
        obj.failure=lambda *args,**kwargs:namespace['failure'](obj,*args,**kwargs)
        failed=False
        try:namespace['preflight'](obj,prompt)
        except GuardError as caught:failed=True;assert str(caught)=='Actor prompt leaves insufficient room inside the context ceiling'
        assert failed==expected and bool(recorded)==expected
        assert state['threshold']==(13000 if expected else 14000)
        cases.append(dict(prompt_tokens=prompt,rejected=failed,resulting_threshold=state['threshold']))
    measurement=read(directory/'worker/measurement.json')
    inputs=[Path(__file__),source,run/'progress.jsonl',run/'performance/window.json',
            attempt/'compaction_monitor.jsonl',attempt/'result.json',directory/'worker/measurement.json']
    result=dict(passed=True,diagnostic_only=True,task_number=40,instance_id='rich_3468',
        measured_window_context_failures=1,prompt_tokens=32275,remaining_context_tokens=493,
        existing_minimum_reserve_tokens=768,excess_over_reserved_budget_tokens=275,
        exact_original_guard_AST_replayed=True,CPU_boundary_cases=cases,
        initial_threshold=14000,adaptive_threshold_after_failure=13000,
        original_GPU_receipt=receipt,runner_step_work_valid=measurement['step_work']['valid'],
        runner_MFU_pct_bounds=[measurement['step_work']['lower_pct'],measurement['step_work']['upper_pct']],
        performance_qualified=False,quality_qualified=False,qualified_MFU_pct=None,
        input_sha256={str(path):sha(path) for path in inputs},
        scope='Exact numeric-input replay of the unchanged protected context guard and backoff. '
              'No model/HTTP/tool execution, prompt content, truncation, output-cap or future '
              'compaction-policy change. This identifies the recorded failure and shows it '
              'occurred inside measurement; it does not attribute prompt growth to host memory '
              'or establish benchmark score loss. Preserve rejected-run diagnostics and all attempts.')
    with (PREP/'context_failure_classification_v662.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('passed','task_number','instance_id','prompt_tokens',
        'remaining_context_tokens','existing_minimum_reserve_tokens','CPU_boundary_cases','performance_qualified')}))
