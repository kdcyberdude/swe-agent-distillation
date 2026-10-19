"""Retain the failed mixed-history gate without treating greedy identity as quality."""
from collections import Counter
import json
from pathlib import Path

from prepare_partition import HERE,ROOT,sha,save
from audit_partition import collector_closure
from inference_adk_readout_10m import boards


def diagnose():
    path=HERE/'cast_mixed_history_closed_audit_v1.json';audit=json.loads(path.read_text());run=Path(audit['run'])
    assert audit['receipt']['exit_code']==1 and not audit['frozen_mixed_history_qualified']
    folder=run/'natural_pipeline';rows={(r['phase'],r['session']):r for r in map(json.loads,(folder/'responses.jsonl').read_text().splitlines())}
    diagnostics=[]
    for session in range(6):
        a,b=[rows[phase,session]['reply']['choices'][0] for phase in ('serial_before','mixed6')]
        assert a['token_ids']==b['token_ids'] and a['text']==b['text'] and a['finish_reason']==b['finish_reason']
        first=None
        for position,(x,y) in enumerate(zip(a['logprobs']['top_logprobs'],b['logprobs']['top_logprobs'],strict=True)):
            delta=max((abs(x[k]-y[k]) for k in x.keys()&y.keys()),default=0)
            if x.keys()!=y.keys() or delta>5e-4:
                first=dict(position=position,generated_token=a['token_ids'][position],serial_top5=x,mixed_top5=y);break
        chosen=max(abs(x-y) for x,y in zip(a['logprobs']['token_logprobs'],b['logprobs']['token_logprobs'],strict=True))
        diagnostics.append(dict(session=session,generated_tokens=len(a['token_ids']),greedy_token_text_finish_identical=True,
            first_probability_gate_difference=first,max_chosen_token_logprob_difference=chosen))
    steps=list(map(json.loads,(run/'request_pipeline_steps.jsonl').read_text().splitlines()))
    batches={phase:dict(sorted(Counter(len(r['scheduled']) for r in steps if r['phase']==phase and r['total_tokens']).items()))
        for phase in ('serial_before','mixed6')}
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-mixed-history-20261018-v1'
    spec=json.loads((HERE/'cast_mixed_history_spec_v1.json').read_text());window=json.loads((job/'whole_job_window.json').read_text())
    report=dict(mixed_candidate_qualified=False,frozen_tolerances_unchanged=True,first_attempt_retained=True,
        observed_greedy_identity=True,probability_gate_failed=True,local_arithmetic_root_cause_identified=False,
        full_quality_qualified=False,native_sampling_quality_qualified=False,performance_gain_qualified=False,
        diagnostics=diagnostics,nonempty_scheduler_batch_size_histograms=batches,collector_closure=collector_closure(run/'performance'),
        whole_cold_model_seconds=window['end_monotonic']-window['start_monotonic'],
        whole_cold_model_power_energy=boards(job/'whole_job_boards.csv',window['start_monotonic'],window['end_monotonic'],spec['serving_gpu_uuids']),
        interpretation='All six differences are already observable at generated position0. Greedy replies remain identical, '
            'but natural agent sampling depends on probabilities; exact text does not qualify that distribution. '
            'The preset frozen gate failed. Batch/chunk geometry changes native arithmetic, but the first causal layer '
            'or kernel is not located by API logprobs. No probability tolerance or previous verdict is changed. '
            'Partial serial/mixed timing remains diagnostic, with no serial-after phase, matched gain or promotion.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),path,folder/'responses.jsonl',run/'request_pipeline_steps.jsonl',job/'whole_job_window.json')})
    output=HERE/'cast_mixed_history_probability_failure_v1.json';save(output,report)
    print(json.dumps(dict(saved=str(output),first_difference_positions=[r['first_probability_gate_difference']['position'] for r in diagnostics],
        all_greedy_replies_identical=True,full_quality_qualified=False)))


if __name__=='__main__':diagnose()
