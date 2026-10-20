"""Measure original MTP2 position survival and a conditional one-draft break-even."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
CODE = ROOT/'benchmarks/training_perf'
PREP = BASE/'preparation/MTP2_marginal_draft_v502_cache'
sys.path.insert(0,str(CODE))
import inference_adk_mtp_acceptance_readout as original


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def summarize_two(samples):
    source = Path(original.__file__)
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='summarize')
    before = deepcopy(node)
    constants = [n for n in ast.walk(node) if isinstance(n,ast.Constant) and type(n.value) is int and n.value==4]
    assert len(constants)==3
    for n in constants:n.value=2
    derived = deepcopy(node)
    for n in constants:n.value=4
    assert ast.dump(node,include_attributes=False)==ast.dump(before,include_attributes=False)
    namespace = dict(vars(original))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[])),
                 '<exact-depth-two-acceptance>','exec'),namespace)
    return namespace['summarize'](samples),dict(source=str(source),source_sha256=sha(source),
        exact_original_AST_inverse=True,integer_depth_constants_changed=3,
        note='Only actual proposal count and both position ranges4->2; all original counter, prefix and sum guards remain.')


def main():
    PREP.mkdir(exist_ok=False)
    audit_path=BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/closed_audit_v502_cache.json'
    audit=read(audit_path)
    assert audit['valid_short_screen'] and not any(audit['campaign_preemptions_by_rank'].values())
    assert not audit['full_campaign_context_failures'] and not audit['metrics']['campaign_task_errors']
    run=Path(audit['run'])
    record=BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'/run.name
    manifest_path=record/'hardware_artifact_manifest.json';manifest=read(manifest_path)
    paths=[run/'performance/window.json',run/'performance/server_metrics.jsonl']
    for path in paths:
        assert path.stat().st_size==manifest[str(path)]['bytes']
        assert sha(path)==manifest[str(path)]['sha256']
    window=read(paths[0]);lo,hi=window['start_monotonic'],window['end_monotonic']
    assert hi-lo==120 and window['warmup_seconds']==480
    samples=[]
    with paths[1].open() as stream:
        for number,line in enumerate(stream,1):
            row=json.loads(line)
            if ('metrics' in row and row['before']['monotonic_ns']/1e9>=lo
                    and row['after']['monotonic_ns']/1e9<=hi):
                samples.append(dict(original_line=number,before=row['before'],after=row['after'],
                    metrics={k.replace(chr(92),''):v for k,v in row['metrics'].items() if 'spec_decode_' in k}))
    assert len(samples)>=2
    acceptance,derivation=summarize_two(samples)
    # Same interior deltas as the independently closed native aggregate counters.
    for row,closed in zip(acceptance['per_rank'],audit['native_speculation_counter_evidence']['per_rank'],strict=True):
        assert row['drafts']==closed['counters']['num_drafts']['delta']
        assert row['accepted']==closed['counters']['num_accepted_tokens']['delta']
    scenarios=[]
    for rank,row in [*[(r['rank'],r) for r in acceptance['per_rank']],('all',acceptance)]:
        drafts=row['drafts'];p0,p1=[value/drafts for value in row['accepted_per_position']]
        one,two=1+p0,1+p0+p1
        scenarios.append(dict(rank=rank,first_position_survival=p0,second_position_survival=p1,
            one_draft_raw_token_proxy=one,two_draft_raw_token_proxy=two,
            second_position_share_of_two_draft_raw_proxy=p1/two,
            one_to_two_round_cost_ratio_required_below=one/two,
            fractional_round_cost_saving_required_above=1-one/two))
    with (PREP/'native_position_samples.jsonl').open('x') as stream:
        for row in samples:stream.write(json.dumps(row)+'\n')
    result=dict(passed=True,source_sha256={str(p):sha(p) for p in
        [Path(__file__),audit_path,manifest_path,*paths,Path(original.__file__),CODE/'inference_adk_qat_mtp_metrics.py']},
        samples=len(samples),boundary_gaps_seconds=[samples[0]['before']['monotonic_ns']/1e9-lo,
            hi-samples[-1]['after']['monotonic_ns']/1e9],acceptance=acceptance,derivation=derivation,
        conditional_one_draft=scenarios,
        assumptions=['Unchanged first-position survival under one-draft scheduling; not measured.',
            'One bonus target token per round; ignores stopping, caps, cancellation and native trimming.',
            'Round cost is an unknown measured quantity. Token/row counts do not establish latency.',
            'For assumed linear target cost T, proposer cost D and fixed cost O summing to1, '
            'C1/C2=(2/3)*T+(1/2)*D+O. Both scaling assumptions are unverified at the actual batch/cache state.'],
        decision='Do not infer a speedup or admit one-draft serving. Use the pending q3 screen first. '
            'If another depth is needed, measure matching one-draft native compatibility, committed positions, '
            'model controls and actual round costs before a serving proposal. Preserve all existing quality gates.',
        serving_policy_changed=False,GPU_work_submitted=False,
        scope='Counter-conserved descriptive survival and conditional cost break-even only. '
            'Neither committed tokens, useful MFU, quality, actual one-draft behavior nor a speed bound.')
    with (PREP/'acceptance_and_break_even.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,samples=len(samples),aggregate=scenarios[-1])))


if __name__=='__main__':
    main()
