"""Prepare native ADK skills and read fixed, category-stratified E4B evaluations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

from agent_profiles import write_mini_submission


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'gemma-4-e4b-it-qat-w4a16-ct'
SKILLS = ('api-schema', 'api-lifecycle', 'terminal-rendering', 'http-client',
          'repository-automation')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def category(task):
    """Public issue text only: never inspect patches, tests or past outcomes."""
    title = task['problem_statement'].splitlines()[0].lower()
    if re.search(r'\b(docs?|documentation|translation|translate|release|workflow|ci|packaging)\b', title):
        return 'repository-automation'
    if task['repo'] == 'Textualize/rich':
        return 'terminal-rendering'
    if task['repo'] in ('psf/requests', 'encode/httpx'):
        return 'http-client'
    if re.search(r'\b(schema|openapi|pydantic|validation|validate|response|query|body|parameter|serialization|serialize|alias)\b', title):
        return 'api-schema'
    return 'api-lifecycle'


def make_split(tasks, canonical, seed='e4b-skills-20261106'):
    groups = defaultdict(list)
    for task in tasks:
        groups[category(task)].append(task)
    rows = []
    for name, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda t: hashlib.sha256(
            (seed + ':' + t['instance_id']).encode()).hexdigest())
        count = max(1, min(len(group) - 1, math.floor(len(group) * 2 / 3))) if len(group) > 1 else 0
        for index, task in enumerate(ordered):
            rows.append(dict(number=canonical.index(task['instance_id']) + 1,
                instance_id=task['instance_id'], repo=task['repo'], category=name,
                partition='development' if index < count else 'holdout'))
    return dict(seed=seed, category_source='public issue title and repository only',
                tasks=sorted(rows, key=lambda row: row['number']))


def prepare(directory, variant, *, skill_names=None, max_output_tokens=None):
    directory = Path(directory)
    output_tokens = max_output_tokens if max_output_tokens is not None else (16384 if variant == 'reference' else 8192)
    if not 4096 <= output_tokens <= 16384:
        raise ValueError('Use an output allowance between 4096 and 16384 tokens')
    c = dict(model=MODEL, command_timeout=300, max_tool_calls=100,
             max_turns=500, task_minutes=180, max_output_tokens=output_tokens)
    selected = list(SKILLS if skill_names is None else skill_names) if variant == 'skills' else []
    if len(set(selected)) != len(selected) or not set(selected) <= set(SKILLS):
        raise ValueError('Choose unique registered category skills')
    if variant == 'skills' and not selected:
        raise ValueError('The skills variant requires at least one category skill')
    write_mini_submission(directory, c)
    if variant in ('workflow', 'skills'):
        prompt = (HERE/'profiles/e4b-skills/system.md').read_text()
        for name in set(SKILLS) - set(selected):
            prompt = re.sub(r'^- ' + re.escape(name) + r':.*\n', '', prompt, flags=re.MULTILINE)
        (directory/'prompts/system.md').write_text(prompt)
        tools = json.loads((HERE/'profiles/e4b-skills/tools.json').read_text())
        path = directory/'agent.yaml'
        path.write_text(path.read_text().replace('tools: [run_command, submit_patch]',
                                                'tools: ' + json.dumps(tools)))
    for name in selected:
        shutil.copytree(HERE/'profiles/e4b-skills/skills'/name, directory/'skills'/name)
    if selected:
        with (directory/'agent.yaml').open('a') as stream:
            stream.write('skills: ' + json.dumps(['skills/' + name for name in selected]) + '\n')
    write(directory/'candidate.json', dict(variant=variant, model=MODEL, skills=selected,
        max_output_tokens=output_tokens, thinking_budget=4096, finetuning=False,
        files_sha256={str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(directory.rglob('*')) if p.is_file()}))
    return directory


def skill_calls(value):
    if isinstance(value, dict):
        call = value.get('function_call')
        if isinstance(call, dict) and call.get('name') == 'load_skill':
            yield call.get('args', {}).get('skill_name')
        for child in value.values():
            yield from skill_calls(child)
    elif isinstance(value, list):
        for child in value:
            yield from skill_calls(child)


def readout(run, split, partition, repository=ROOT, scoring_mask=None):
    from single_gpu_readout import load_lines, readout as inference_readout
    run = Path(run)
    selected = [row for row in split['tasks'] if partition == 'all' or row['partition'] == partition]
    expected = {row['instance_id']: row for row in selected}
    cohort = json.loads((run/'cohort.json').read_text())
    if {row['instance_id'] for row in cohort} != set(expected):
        raise ValueError('The measured cohort does not exactly match the frozen partition')
    metrics = inference_readout(run, MODEL, Path(repository))
    metrics['full_cohort'] = len(expected) == len(split['tasks'])
    metrics['partition'] = partition
    metrics['resolve_rate'] = metrics['resolved'] / len(expected)
    metrics['grading_coverage'] = metrics['graded'] / len(expected)
    metrics['cases'] = {}
    buckets = defaultdict(lambda: dict(attempts=0, resolved=0, graded=0, skill_load_calls=0))
    details = []
    for row in load_lines(run/MODEL/'progress.jsonl'):
        public = expected[row['instance_id']]
        resolved = bool(row.get('verification', {}).get('resolved'))
        graded = row.get('verification', {}).get('pytest_exit_code', -1) >= 0
        calls = [name for event in load_lines(run/MODEL/'episodes'/row['instance_id']/'events.jsonl')
                 for name in skill_calls(event)]
        bucket = buckets[public['category']]
        bucket['attempts'] += 1
        bucket['resolved'] += resolved
        bucket['graded'] += graded
        bucket['skill_load_calls'] += len(calls)
        metrics['cases'][str(public['number'])] = resolved
        details.append(public | dict(resolved=resolved, graded=graded, skill_load_calls=calls,
                                     elapsed_seconds=row['elapsed_seconds']))
    metrics['categories'] = dict(buckets)
    metrics['case_details'] = sorted(details, key=lambda row: row['number'])
    metrics['raw_cases'] = dict(metrics['cases'])
    if scoring_mask is not None:
        eligible = set(map(str, scoring_mask['eligible_task_numbers']))
        metrics['cases'] = {number: passed for number, passed in metrics['raw_cases'].items()
                            if number in eligible}
        for name, bucket in buckets.items():
            cases = [row for row in details if row['category'] == name and str(row['number']) in eligible]
            bucket.update(regression_tasks=len(cases), regression_resolved=sum(row['resolved'] for row in cases))
    metrics['scoring_qualified'] = scoring_mask is not None and bool(metrics['cases'])
    metrics['regression_tasks'] = len(metrics['cases']) if scoring_mask is not None else None
    metrics['regression_resolved'] = sum(metrics['cases'].values()) if scoring_mask is not None else None
    metrics['regression_resolve_rate'] = (sum(metrics['cases'].values()) / len(metrics['cases'])
        if metrics['scoring_qualified'] else None)
    metrics['contract_valid'] = metrics['isolated_tasks'] == len(expected) and metrics['max_served_combined_context'] <= 32768
    return metrics


def evaluate(args):
    """One bounded run, with official runner cleanup on interruption."""
    run = args.run.resolve()
    if not run.is_relative_to(Path('/alex/gemma_swe_artifacts')) or run.exists():
        raise ValueError('Use a new run directory on the artifact disk')
    log = run.parent/'logs'/(run.name + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(HERE/'single_gpu.py'), '--repository-root', str(args.repository),
        '--records-root', str(args.records_root), '--output', str(run), '--gpu-uuid', args.gpu_uuid,
        '--models', 'e4b', '--task-minutes', '180', '--submission-dir', str(args.submission),
        '--image', args.image, '--competition-settings']
    if args.partition != 'all':
        command += ['--task-selection', str(args.split.parent/(args.partition + '.json'))]
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    with log.open('x') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout_seconds)
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
    if code:
        raise RuntimeError(f'Evaluation exited {code}; retained log: {log}')
    result = readout(run, json.loads(args.split.read_text()), args.partition, args.repository,
                     json.loads(args.scoring_mask.read_text()) if args.scoring_mask else None)
    write(run/'result.yaml', result)
    write(args.output, result)
    return result


def compare(reference, candidate):
    if not reference['cases'] or set(reference['cases']) != set(candidate['cases']):
        raise ValueError('Compare identical canonical task sets')
    gained = [k for k, v in candidate['cases'].items() if v and not reference['cases'][k]]
    lost = [k for k, v in reference['cases'].items() if v and not candidate['cases'][k]]
    return dict(reference_resolved=sum(reference['cases'].values()), candidate_resolved=sum(candidate['cases'].values()),
                attempts=len(reference['cases']), gained_task_numbers=sorted(map(int, gained)),
                lost_task_numbers=sorted(map(int, lost)),
                difference_percentage_points=100*(sum(candidate['cases'].values())-sum(reference['cases'].values()))/len(reference['cases']),
                reference_raw_resolved=reference['resolved'],candidate_raw_resolved=candidate['resolved'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    split_parser = commands.add_parser('split')
    split_parser.add_argument('--tasks', type=Path, required=True)
    split_parser.add_argument('--task-ids', type=Path, default=ROOT/'benchmarks/task_ids.json')
    split_parser.add_argument('--output', type=Path, required=True)
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--variant', choices=('reference', 'compact', 'workflow', 'skills'), required=True)
    prepare_parser.add_argument('--output', type=Path, required=True)
    prepare_parser.add_argument('--skill-names', nargs='+', choices=SKILLS)
    prepare_parser.add_argument('--max-output-tokens', type=int)
    read_parser = commands.add_parser('readout')
    read_parser.add_argument('--run', type=Path, required=True)
    read_parser.add_argument('--split', type=Path, required=True)
    read_parser.add_argument('--partition', choices=('development', 'holdout', 'all'), required=True)
    read_parser.add_argument('--repository', type=Path, default=ROOT)
    read_parser.add_argument('--scoring-mask', type=Path)
    read_parser.add_argument('--output', type=Path, required=True)
    evaluate_parser = commands.add_parser('evaluate')
    evaluate_parser.add_argument('--run', type=Path, required=True)
    evaluate_parser.add_argument('--submission', type=Path, required=True)
    evaluate_parser.add_argument('--split', type=Path, required=True)
    evaluate_parser.add_argument('--partition', choices=('development', 'holdout', 'all'), required=True)
    evaluate_parser.add_argument('--repository', type=Path, required=True)
    evaluate_parser.add_argument('--records-root', type=Path, default=ROOT/'benchmarks/inference_records')
    evaluate_parser.add_argument('--gpu-uuid', required=True)
    evaluate_parser.add_argument('--image', required=True)
    evaluate_parser.add_argument('--scoring-mask', type=Path)
    evaluate_parser.add_argument('--timeout-seconds', type=int, default=2400)
    evaluate_parser.add_argument('--output', type=Path, required=True)
    compare_parser = commands.add_parser('compare')
    compare_parser.add_argument('--reference', type=Path, required=True)
    compare_parser.add_argument('--candidate', type=Path, required=True)
    compare_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'split':
        tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
        result = make_split(tasks, json.loads(args.task_ids.read_text()))
        result['public_inputs_sha256'] = hashlib.sha256(json.dumps([
            {key: task[key] for key in ('instance_id', 'repo', 'base_commit', 'problem_statement')}
            for task in tasks], sort_keys=True).encode()).hexdigest()
        write(args.output/'split.json', result)
        for partition in ('development', 'holdout'):
            write(args.output/(partition + '.json'), [row['number'] for row in result['tasks']
                                                    if row['partition'] == partition])
        print(json.dumps({partition: sum(row['partition'] == partition for row in result['tasks'])
                          for partition in ('development', 'holdout')}))
        return
    if args.command == 'prepare':
        prepare(args.output, args.variant, skill_names=args.skill_names,
                max_output_tokens=args.max_output_tokens)
        print(json.dumps(dict(submission=str(args.output))))
        return
    if args.command == 'evaluate':
        result = evaluate(args)
    elif args.command == 'readout':
        result = readout(args.run, json.loads(args.split.read_text()), args.partition, args.repository,
                         json.loads(args.scoring_mask.read_text()) if args.scoring_mask else None)
    else:
        result = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    write(args.output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
