"""Prepare a Kaggle or local six-GPU 31B reference run; never launch a job."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys


HERE = Path(__file__).resolve().parent
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from local_settings import DEFAULTS, add_options, validate
from agent_profiles import archive_submission, write_mini_submission


def source(cell):
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def task_selection(limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Task limit must be positive")
    tasks_path = ROOT / "data/tasks.jsonl"
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
    if limit is not None and limit > len(tasks):
        raise ValueError(f"Requested {limit} tasks, but the local dataset has {len(tasks)}")
    canonical = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    selected = [{"number": canonical.index(task["instance_id"]) + 1,
                 "instance_id": task["instance_id"]} for task in tasks[:limit]]
    return {"available": len(tasks), "selected": selected,
            "tasks_sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest()}


def prepare(owner, output, *, local=False, limit=None, options=None):
    if not local and not re.fullmatch(r"[A-Za-z0-9_-]+", owner or ""):
        raise ValueError("Use your Kaggle username, without a URL or slash")
    selection = task_selection(limit) if local else None
    lock = json.loads((HERE / "source-lock.json").read_text())
    for name, digest in lock["sources"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pinned organizer source changed: {name}")

    if local:
        settings = DEFAULTS | (options or {})
        validate(settings)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        write_local_files(output, selection, settings)
        print(f"Prepared {output}: {len(selection['selected'])} eligible tasks, {settings['minutes']} benchmark minutes. No inference started.")
        return

    notebook = json.loads((HERE / "organizer.ipynb").read_text())
    cells = notebook["cells"]
    old_model = "MODEL_NAME = 'gemma-4-12b-it-qat-w4a16-ct'"
    if source(cells[4]).count(old_model) != 1:
        raise ValueError("Organizer model-selection cell no longer matches")
    cells[4]["source"] = source(cells[4]).replace(old_model, f"MODEL_NAME = '{MODEL}'")

    # Check mounted inputs before the organizer's package installation runs.
    wheel_guard = f"""# Reproduction guard: refuse changed wheelhouse inputs.
import hashlib as _repro_hashlib
import json as _repro_json
from pathlib import Path as _ReproPath
_repro_lock = _repro_json.loads({json.dumps(json.dumps(lock['wheelhouse']))})
_repro_wh = _ReproPath('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
_repro_files = sorted(p.name for p in _repro_wh.glob('*.whl'))
if _repro_files != _repro_lock['filenames']:
    raise RuntimeError('Mounted wheelhouse differs from the pinned organizer reference')
for _repro_name, _repro_digest in _repro_lock['inspected_sha256'].items():
    if _repro_hashlib.sha256((_repro_wh / _repro_name).read_bytes()).hexdigest() != _repro_digest:
        raise RuntimeError(f'Inspected organizer wheel changed: {{_repro_name}}')

"""
    cells[2]["source"] = wheel_guard + source(cells[2])

    gpu_check = (
        "if len(_repro_gpus) != 4 or any(name != 'NVIDIA L4' for name in _repro_gpus):\n"
        "    raise RuntimeError(f'Competition hardware requires four NVIDIA L4 GPUs; got {_repro_gpus}')\n"
    )
    # Run after installation/environment setup, before any server is started.
    runtime_guard = f"""# Reproduction guard: require competition GPU layout and package versions.
import importlib.metadata as _repro_metadata
import torch as _repro_torch
_repro_versions = _repro_json.loads({json.dumps(json.dumps(lock['package_versions']))})
for _repro_package, _repro_expected in _repro_versions.items():
    _repro_actual = _repro_metadata.version(_repro_package)
    if _repro_actual != _repro_expected:
        raise RuntimeError(f'{{_repro_package}}: expected {{_repro_expected}}, got {{_repro_actual}}')
_repro_gpus = [_repro_torch.cuda.get_device_name(i) for i in range(_repro_torch.cuda.device_count())]
{gpu_check}
(WORKING_DIR / 'reproduction-provenance.json').write_text(_repro_json.dumps({{
    'model': MODEL_NAME,
    'model_version': 2,
    'packages': _repro_versions,
    'gpus': _repro_gpus,
    'parallelism': {{'tensor': 4, 'pipeline': 1}},
    'reference': {lock['notebook_url']!r},
}}, indent=2))

"""
    cells[8]["source"] = runtime_guard + source(cells[8])
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    metadata = json.loads((HERE / "organizer-kernel-metadata.json").read_text())
    metadata.pop("id_no", None)  # Do not address the organizer's existing notebook.
    metadata.update(
        id=f"{owner}/gemma31b-official-adk-reproduction",
        title="Gemma31B Official ADK Reproduction",
        code_file="gemma31b.ipynb",
        is_private=True,
        docker_image_pinning_type="original",
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "gemma31b.ipynb").write_text(json.dumps(notebook, indent=2) + "\n")
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {output}. No remote job or inference was started.")


def write_local_files(output, selection, settings):
    for name in ("benchmark.py", "runtime.py", "local_settings.py", "agent_profiles.py", "context_monitor.py", "source-lock.json"):
        shutil.copyfile(HERE / name, output / name)
    for profile in ('mini-swe', 'pi'):
        write_mini_submission(output / f'{profile}-submission', settings, profile)
    if settings['agent_profile'] in ('mini-swe', 'pi') and settings['submission_dir'] is None:
        archive_submission(output / f"{settings['agent_profile']}-submission", output / 'submission.zip')
    settings = dict(settings, repository_root=str(ROOT))
    (output / "run-config.json").write_text(json.dumps(settings, indent=2) + "\n")
    (output / "selected-tasks.json").write_text(json.dumps(selection, indent=2) + "\n")
    (output / "Dockerfile").write_text(
        "FROM ghcr.io/astral-sh/uv:0.11.16 AS uv\n"
        "FROM vllm/vllm-openai:v0.19.1\n"
        "COPY --from=uv /uv /usr/local/bin/uv\n"
        "COPY wheelhouse /wheelhouse\n"
        'RUN uv pip install --python "$(command -v python3)" --find-links /wheelhouse /wheelhouse/*.whl && \\\n'
        '    uv pip install --python "$(command -v python3)" --no-deps --reinstall /wheelhouse/*.whl\n'
    )
    (output / ".dockerignore").write_text("**\n!Dockerfile\n!wheelhouse/\n!wheelhouse/*.whl\n")
    launcher = """#!/usr/bin/env bash
set -euo pipefail
REPRO_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec uv run --no-project "$REPRO_DIR/benchmark.py" "$@"
"""
    (output / "run-local.sh").write_text(launcher)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Your Kaggle username (Kaggle mode only)")
    parser.add_argument("--local", action="store_true", help="Prepare a local Docker run on physical GPUs 0–5")
    parser.add_argument("--limit", type=int, help="Optional local cohort filter; default: all 129 downloaded tasks")
    parser.add_argument("--list-tasks", action="store_true", help="Show selected local task IDs without preparing or running")
    parser.add_argument("--output", type=Path, help="A new output directory")
    add_options(parser)
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps(task_selection(args.limit), indent=2))
        return
    if args.output is None:
        parser.error("--output is required when preparing a run")
    options = {key: getattr(args, key) for key in DEFAULTS}
    if not args.local and (args.limit is not None or options != DEFAULTS):
        parser.error("Benchmark overrides apply to --local runs")
    try:
        prepare(args.owner, args.output, local=args.local, limit=args.limit, options=options)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
