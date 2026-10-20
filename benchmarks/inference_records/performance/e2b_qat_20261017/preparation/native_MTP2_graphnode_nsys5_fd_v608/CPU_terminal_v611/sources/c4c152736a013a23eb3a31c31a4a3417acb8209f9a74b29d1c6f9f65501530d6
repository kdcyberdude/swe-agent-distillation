"""Profile once inside the recorded measurement window; preserve the native entry."""
import argparse
import ast
from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import runpy
import time
from urllib.request import Request, urlopen


OFFSET_SECONDS = 20
TRACE_SECONDS = 5
HTTP_TIMEOUT_SECONDS = 10
WINDOW_WAIT_SECONDS = 300


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def post(port):
    with urlopen(Request(f'http://127.0.0.1:{port}/start_profile', method='POST'),
                 timeout=HTTP_TIMEOUT_SECONDS) as reply:
        return reply.status


def profile_window(settings, directory, stopped, seconds, *, binding=None,
                   clock=time.monotonic, request=post):
    directory = Path(directory)
    arm, schedule, receipt = [directory / f'kernel_profile_{name}.json'
                              for name in ('arm', 'schedule', 'request')]
    # Exclusive creation also prevents a second helper from issuing another POST.
    if any(path.exists() for path in (arm, schedule, receipt)):
        return
    try:
        write(arm, dict(at=clock(), offset_seconds=OFFSET_SECONDS,
            trace_seconds=TRACE_SECONDS, window_wait_seconds=WINDOW_WAIT_SECONDS,
            source_sha256=sha(__file__), controller_binding=binding))
    except FileExistsError:
        return
    try:
        if seconds not in (120, 600):
            raise ValueError('Require the original bounded measurement duration')
        path = directory / 'performance/window.json'
        deadline = clock() + WINDOW_WAIT_SECONDS
        while True:
            if stopped.is_set():
                raise ValueError('Campaign stopped before profiling')
            try:
                window = json.loads(path.read_text())
                break
            except (FileNotFoundError, json.JSONDecodeError):
                if clock() >= deadline:
                    raise ValueError('Timed out waiting for the recorded measurement window')
                stopped.wait(min(.1, deadline - clock()))
        start = window['start_monotonic']
        campaign_start = window['campaign_start_monotonic']
        warmup = window['warmup_seconds']
        if (any(type(value) not in (int, float) or not math.isfinite(value)
                for value in (start, campaign_start, warmup))
                or campaign_start <= 0 or start < campaign_start
                or warmup != settings.get('measurement_warmup_seconds', 0)
                or abs(start - campaign_start - warmup) > 1e-6):
            raise ValueError('Invalid or mismatched recorded measurement clocks')
        target, end = start + OFFSET_SECONDS, start + seconds
        write(schedule, dict(window=window, target_monotonic=target,
            planned_end_monotonic=end, observed_at=clock()))
        if clock() < target and stopped.wait(target - clock()):
            raise ValueError('Campaign stopped before the scheduled profile')
        current = json.loads(path.read_text())
        if (current != window or 'end_monotonic' in current
                or 'campaign_error' in current or 'cleanup_before' in current):
            raise ValueError('Measurement window changed or campaign already closed')
        now = clock()
        if (stopped.is_set() or now < target or now > target + 2
                or now + HTTP_TIMEOUT_SECONDS + TRACE_SECONDS >= end):
            raise ValueError('Missed the bounded profile start inside measurement')
        status = request(settings['port'])
        write(receipt, dict(status=status, requested_at=now, at=clock(),
            target_monotonic=target, window_start_monotonic=start,
            planned_end_monotonic=end))
    except Exception as error:
        write(receipt, dict(error=f'{type(error).__name__}: {error}', at=clock()))


def controller_tree(source):
    tree = ast.parse(source)
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    original = deepcopy(run)
    campaign = next(node for node in run.body if isinstance(node, ast.FunctionDef) and node.name == 'campaign')
    profiles = [node for node in campaign.body if isinstance(node, ast.FunctionDef) and node.name == 'profile']
    if len(profiles) != 1:
        raise ValueError('Original nested profile function changed')
    profile = profiles[0]
    expected = ast.parse('''
def profile():
    if not stopped.wait(settings.get('measurement_warmup_seconds', 0) + 45):
        from urllib.request import Request, urlopen
        try:
            with urlopen(Request(f"http://127.0.0.1:{settings['port']}/start_profile", method='POST'), timeout=10) as reply:
                write(directory / 'kernel_profile_request.json', dict(status=reply.status, at=time.monotonic()))
        except Exception as error:
            write(directory / 'kernel_profile_request.json', dict(error=str(error), at=time.monotonic()))
''').body[0]
    if ast.dump(profile, include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError('Original profiling timer changed')
    profile.body = ast.parse('_profile_recorded_window(settings, directory, stopped, seconds)').body
    derived = deepcopy(run)
    profile.body = expected.body
    if ast.dump(run, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Undeclared native controller change')
    return ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[]))


def install(qat, expected):
    path = Path(qat.__file__)
    if sha(path) != expected or qat.run.__globals__ is not vars(qat):
        raise ValueError('Original native controller identity changed')
    tree = controller_tree(path.read_text())
    proof = dict(original_controller=str(path), original_controller_sha256=expected,
        override_source_sha256=sha(__file__), exact_original_AST_inverse=True,
        derived_AST_sha256=hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
        live_module_globals_preserved=True)
    # fork_run installs observe_campaign later. A copied globals dictionary would
    # silently bypass its preload/fork and resource guards.
    qat._profile_recorded_window = partial(profile_window, binding=proof)
    exec(compile(tree, '<recorded-window-native-controller>', 'exec'), vars(qat))
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if spec.get('kernel_profile') is not True:
        raise ValueError('This entry is only for the bounded CUDA diagnostic')
    import inference_adk_qat_run as qat
    proof = install(qat, spec['profile_controller_source_sha256'])
    write(args.output.parent / 'profile_window_binding.json', proof)
    runpy.run_module('inference_adk_qat_fd_run', run_name='__main__')


if __name__ == '__main__':
    main()
