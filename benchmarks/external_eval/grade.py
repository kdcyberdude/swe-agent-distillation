"""Admission grading with the official swegemma verifier (subprocess/notebook sandbox, offline).

Runs inside gemma-swe-external-eval:<date>. Usage: grade.py <ids.json> [modes...]
  reference -> the task's reference patch must resolve
  noop      -> a patch adding one untracked text file (empty-equivalent) must NOT resolve
  candidate -> /candidates/<instance_id>.patch
Writes /kaggle/working/summary.json and per-task logs under /kaggle/working/test_output/<mode>/.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, '/reproduction')
import runtime  # noqa: E402

runtime.setup_environment()
from readonly_inputs import install  # noqa: E402

install(runtime.DATA)
from swegemma.config import EvalConfig  # noqa: E402
from swegemma.evaluate import resolve_task_snapshot_paths  # noqa: E402
from swegemma.harness.verification import verify_task  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402
from swegemma.sandbox.subprocess import SubprocessManager  # noqa: E402

NOOP = ('diff --git a/NOOP_CONTROL.txt b/NOOP_CONTROL.txt\nnew file mode 100644\n--- /dev/null\n'
        '+++ b/NOOP_CONTROL.txt\n@@ -0,0 +1 @@\n+no-op control\n')

ids = set(json.loads(Path(sys.argv[1]).read_text()))
modes = sys.argv[2:] or ['reference', 'noop']
work = Path('/kaggle/working')
data = runtime.DATA
config = EvalConfig(tasks_path=data / 'tasks.jsonl', snapshots_dir=data / 'snapshots', results_dir=work / 'official',
                    submission_dir=work, models=None, sandbox='subprocess', wheels_dir=Path('/public-wheels'),
                    timeout_seconds=300, verification_timeout_seconds=300, max_time_minutes=180,
                    max_tool_calls=100, max_turns=500)
results = []


def missing_modules(text):
    return sorted({line.split('ModuleNotFoundError:', 1)[1].strip()
                   for line in text.splitlines() if 'ModuleNotFoundError:' in line})


async def main():
    gate = asyncio.Semaphore(int(__import__('os').environ.get('GRADE_CONCURRENCY', '4')))

    async def one(task, mode):
        async with gate:
            if mode == 'reference':
                patch_text = task.patch
            elif mode == 'noop':
                patch_text = NOOP
            else:
                path = Path('/candidates') / f'{task.instance_id}.patch'
                patch_text = path.read_text() if path.exists() else ''
            row = dict(instance_id=task.instance_id, mode=mode)
            start = time.perf_counter()
            if not patch_text.strip():
                row.update(resolved=False, status='no_patch')
            else:
                manager = SubprocessManager(base_dir=work / 'tmp')
                snapshot, base, patch = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
                r = await verify_task(manager, config, task, snapshot, base_snapshot_path=base, patch_path=patch,
                                      agent_patch=patch_text, start_time=time.perf_counter())
                out = work / 'test_output' / mode
                out.mkdir(parents=True, exist_ok=True)
                (out / f'{task.instance_id}.log').write_text(r.test_output or '')
                row.update(resolved=r.resolved, test_exit_code=r.test_exit_code, error=r.error,
                           missing_dependencies=missing_modules(r.test_output or ''))
            row['seconds'] = round(time.perf_counter() - start, 1)
            results.append(row)
            (work / 'summary.json').write_text(json.dumps(
                sorted(results, key=lambda r: (r['instance_id'], r['mode'])), indent=1))
            print(json.dumps(row), flush=True)

    tasks = [t for t in load_tasks(data / 'tasks.jsonl') if t.instance_id in ids]
    await asyncio.gather(*(one(t, m) for t in tasks for m in modes))

asyncio.run(main())
