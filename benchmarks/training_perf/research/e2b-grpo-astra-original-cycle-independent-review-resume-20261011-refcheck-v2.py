# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Default-off immutable refcheck successor: disjoint CPUs and strict setup/start."""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE/'e2b-grpo-astra-original-cycle-resume-20261011-refcheck-v1.py'
ORIGINAL_SHA = '201c78046a58b5f874565c4c030704fd330c44f7eea3f004b6984097af99564d'
PARENT_SHA = 'b4db74fa8cad8342f3b8dbcfb6d97c2fbde45ad4de9c9d0f4e01428825db9822'
RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transform(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Exact immutable source seam changed')
        changed = changed.replace(before, after)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'Exact inverse seam changed')
        inverse = inverse.replace(after, before)
    require(inverse == source, 'Whole-source inverse failed')
    return changed


def runner_source(raw):
    require(hashlib.sha256(raw).hexdigest() == RUNNER_SHA, 'Frozen original runner bytes')
    before = '        (run_dir / "verification_setup.log").write_text(setup.stdout + setup.stderr)\n'
    after = before + ('        if setup.returncode:\n'
                     '            return {"resolved": False, "failure_stage": "postpatch_setup", "setup_exit_code": setup.returncode}\n')
    return transform(raw.decode(), [(before, after)])


def install_runner(runner):
    source = runner_source(Path(runner.__file__).read_bytes())
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'verify']
    require(len(nodes) == 1, 'Exactly the original verify function')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(runner.__file__)+':strict-postpatch-setup', 'exec'), vars(runner))


def helpers_for(original_factory, source, expected_image):
    require(hashlib.sha256(source.encode()).hexdigest() == PARENT_SHA, 'Frozen original ownership helpers')
    require(re.fullmatch(r'sha256:[0-9a-f]{64}', expected_image), 'Concrete current image identity')
    changed = transform(source, [("'--cpuset-cpus=12,13'", "'--cpuset-cpus=40,41'"),
        ("['CpusetCpus'] == '12,13'", "['CpusetCpus'] == '40,41'")])
    helpers = original_factory(changed)

    @contextmanager
    def collector(directory, token, workspace_directory):
        original, index = subprocess.run, 0
        def recorded(args, *positional, **kwargs):
            nonlocal index
            is_run = isinstance(args, (list, tuple)) and list(args[:2]) in (['docker','run'], ['/usr/bin/docker','run'])
            if not is_run:
                return original(args, *positional, **kwargs)
            directory.mkdir(parents=True, exist_ok=True)
            helpers.cleanup_containers(directory, token, original)
            intent, adjusted = helpers.docker_intent(list(args), directory, token, index, workspace_directory)
            receipt_path = directory/f'docker{index}.started.json'
            index += 1
            result = original(adjusted, *positional, **kwargs)
            if result.returncode:
                return result  # Outer original finally uses prewritten intent.
            identifier = result.stdout.strip()
            require(re.fullmatch(r'[0-9a-f]{64}', identifier), 'Actual Docker run must return one full CID')
            checked = original(['/usr/bin/docker','container','inspect',identifier],
                               capture_output=True,text=True,timeout=5)
            require(checked.returncode == 0, 'Cannot validate newly started owned container')
            values = json.loads(checked.stdout)
            require(len(values) == 1, 'One actual started container')
            value = values[0]
            actual = helpers.container_owned(value, intent)  # Unchanged ownership gate.
            require(actual == identifier, 'Inspected full CID differs from Docker return')
            compliant = helpers.container_compliant(value)
            row = dict(container_id=actual, image_id=value['Image'], resource_compliant=compliant,
                expected_image_id=expected_image, token=token, collector_pid=intent['collector_pid'],
                workspace=intent['workspace'], name=intent['name'], host_config={key:value['HostConfig'][key]
                    for key in ('Memory','NanoCpus','PidsLimit','CpusetCpus','Privileged')})
            helpers.owner.write(receipt_path, row)
            require(compliant and value['Image'] == expected_image, 'Actual owned image/resources differ before bootstrap/test')
            return result
        subprocess.run = recorded
        try:
            yield
        finally:
            subprocess.run = original
    helpers.collector_docker_receipts = collector
    return helpers


def prepared():
    raw = ORIGINAL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == ORIGINAL_SHA, 'Frozen original refcheck')
    source = transform(raw.decode(), [
        ('set(os.sched_getaffinity(0)) == {12, 13}', 'set(os.sched_getaffinity(0)) == {40, 41}'),
        ('Root must allocate CPU12,13 and empty CUDA', 'Root must allocate CPU40,41 and empty CUDA'),
        ('    runner = load(ROOT / "benchmarks/run_one.py", "_e2b_original_refcheck_runner")',
         '    runner = load(ROOT / "benchmarks/run_one.py", "_e2b_original_refcheck_runner")\n    install_runner(runner)'),
        ('    helpers = docker_helpers((HERE / "e2b_full_cycle_parent_v3.py").read_text())',
         '    helpers = helpers_for(docker_helpers, (HERE / "e2b_full_cycle_parent_v3.py").read_text(), args.expected_image_id)'),
    ])
    namespace = {'__name__':'_independently_reviewed_refcheck_v2', '__file__':str(ORIGINAL),
                 'install_runner':install_runner, 'helpers_for':helpers_for}
    exec(compile(source, str(ORIGINAL)+':reviewed-successor-v2', 'exec'), namespace)
    return namespace


def main():
    if '--root-run-refcheck' in sys.argv:
        require('--successor-sha256' in sys.argv, 'Explicit root-sealed successor SHA required')
        index = sys.argv.index('--successor-sha256')
        require(index+1 < len(sys.argv), 'Concrete successor SHA')
        expected = sys.argv[index+1]
        require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == expected, 'Root-sealed successor changed')
        del sys.argv[index:index+2]
    return prepared()['main']()


if __name__ == '__main__':
    raise SystemExit(main())
