"""Default-off selected SFT PM controller using the unchanged admitted binary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / 'pm_sft_pcie_controller_v1.py'
BASE_SHA256 = '9976f0b448ae23036373cfe9dbacd1d6f136f515333cd42bdc9b9d724ef792dc'
PATCHES = (
    ('RANK_WRAPPER = HERE / "pm_sft_pcie_rank_v1.py"',
     'RANK_WRAPPER = HERE / "e2b_selected_pm_rank_resume_20261008.py"'),
    ('arguments[arguments.index("--model") + 1] != "31b"',
     'arguments[arguments.index("--model") + 1] != "e2b"'),
    ('Pin the current31B worker and let this controller set its fresh output',
     'Pin the current E2B worker and let this controller set its fresh output'),
    ('synchronized six-rank measured31B update', 'synchronized six-rank selected E2B update'),
    ('config = {"token": token, "uuids": uuids, "repetition": args.repetition, "worker_sha256": args.worker_sha256}',
     'config = {"token": token, "uuids": uuids, "repetition": args.repetition, "worker_sha256": args.worker_sha256,\n'
     '        "selected_plan": str(_selected_plan_path), "selected_plan_sha256": sha(_selected_plan_path),\n'
     '        "rank_adapter_sha256": sha(RANK_WRAPPER), "output": str(args.output)}'),
    ('"--nproc-per-node=6",\n        str(RANK_WRAPPER), "--worker-sha256", args.worker_sha256,',
     '"--nproc-per-node=6", "--",\n        str(RANK_WRAPPER), "--run", "--worker-sha256", args.worker_sha256,'),
    ('    record["trainer_command"] = command\n',
     '    record["trainer_command"] = command\n'
     '    record["selected_plan_sha256"] = sha(_selected_plan_path)\n'
     '    record["selected_controller_source_fork_sha256"] = _selected_controller_source_fork_sha256\n'
     '    record["original_SFT_source_forks"] = 0\n'
     '    record["Kineto_enabled"] = False\n'),
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def controller_source():
    require(sha(BASE) == BASE_SHA256, 'Sealed PM controller changed')
    source = BASE.read_text()
    for before, after in PATCHES:
        require(source.count(before) == 1, 'Unique selected controller seam changed')
        source = source.replace(before, after, 1)
    return source


def admitted(plan):
    require(plan.get('dispatch_admitted') is True and plan['schema'] == 'e2b_selected_PM_plan_v1',
            'Selected PM controller requires root admission')
    require(plan['PM']['physical_GPU'] == 2 and plan['PM']['selected_repetition'] == 1
            and plan['norm_arm'] == 'fused' and plan['norm_candidate_ranks'] == list(range(6)),
            'Selected PM source/operation scope changed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids'], 'Exact ordered six-GPU lease required')
    require(len(os.sched_getaffinity(0)) == 26, 'Inherited allocation must contain exactly26 cores')
    require('--profile' not in plan['trainer_arguments'] and '--profile-shapes' not in plan['trainer_arguments']
            and '--quality-inputs' not in plan['trainer_arguments'] and '--export-adapters' not in plan['trainer_arguments']
            and '--output' not in plan['trainer_arguments'], 'PM job must use one original training update without Kineto/quality/export')
    arguments = plan['trainer_arguments']
    require(arguments[arguments.index('--repeats') + 1] == '1', 'Exactly one selected update required')
    for path, expected in plan['source_sha256'].items():
        require(sha(path) == expected, 'Frozen selected PM source changed: ' + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
                          'PM_calls': 0, 'binary_rebuilt': False, 'automatic_promotion': False}))
        return
    require(args.plan and args.output, 'Declare admitted plan and fresh output')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Selected PM170s worker cap')))
    signal.alarm(170)
    plan = json.loads(args.plan.read_text())
    admitted(plan)
    source = controller_source()
    fork_sha = hashlib.sha256(source.encode()).hexdigest()
    require(fork_sha == plan['controller_source_fork_sha256'], 'Reviewed selected controller fork differs')
    cores = sorted(os.sched_getaffinity(0))
    sys.argv = [str(BASE), '--run', '--enable-pm', '--selected-gpu', '2', '--repetition', '1',
        '--sampling-seconds', '15', '--trainer-timeout', '150', '--native-rss-gib', '207',
        '--worker-sha256', plan['source_sha256'][plan['sft_worker']],
        '--collector-cores', ','.join(map(str, cores[24:])), '--trainer-cores', ','.join(map(str, cores[:24])),
        '--output', str(args.output), '--', *plan['trainer_arguments']]
    namespace = {'__name__': '_e2b_selected_PM_controller_fork', '__file__': str(Path(__file__).resolve()),
                 '_selected_plan_path': args.plan.resolve(), '_selected_controller_source_fork_sha256': fork_sha}
    exec(compile(source, str(BASE) + ':selected_PM_controller_source_fork', 'exec'), namespace)
    namespace['main']()
    signal.alarm(0)


if __name__ == '__main__':
    main()
