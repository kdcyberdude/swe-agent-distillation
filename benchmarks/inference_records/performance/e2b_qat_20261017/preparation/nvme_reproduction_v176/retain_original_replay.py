"""Retain the stopped diagnostic replay, including shutdown-generated failures."""
import importlib.util
import json
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4].parent
OUT = HERE / 'post_firmware_original_adk_v1'
source = Path(json.loads((OUT / 'controller/campaign_location.json').read_text())['directory'])
spec = importlib.util.spec_from_file_location('retainer', ROOT / 'benchmarks/retain_inference.py')
retainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retainer)
retainer.RECORDS = OUT / 'retained_inference'

rows = []
directories = sorted((source / 'episodes').glob('*')) + sorted((source / 'prior_attempts').glob('*/*'))
for directory in directories:
    if not directory.is_dir():
        continue
    retained = retainer.retain_episode(directory)
    if retained is not None:
        rows.append(dict(source=str(directory), retained=str(retained.relative_to(OUT))))
(OUT / 'episode_retention.json').write_text(json.dumps(dict(
    source=str(source), entries=rows, completed_unix=time.time(),
    qualification='Includes rapid task-launch errors after the hardware guard removed the container. Counts do not represent successful inference or completed tasks.'), indent=2) + '\n')

destination = OUT / 'retained_campaign'
destination.mkdir(exist_ok=False)
names = ['config.json', 'server_config.json', 'server-ready.json', 'summary.json',
         'progress.jsonl', 'server.log', 'vllm_native.log', 'fork_ready.json',
         'fork_server.log', 'server_processes.json', 'server_cpu_affinity.json']
for name in names:
    if (source / name).is_file():
        shutil.copyfile(source / name, destination / name)
if (source / 'performance').is_dir():
    shutil.copytree(source / 'performance', destination / 'performance')
raw = {}
for name in ['step_work', 'kernel_profile', 'batch_tuning']:
    for path in (source / name).rglob('*'):
        if path.is_file() and not path.is_symlink():
            raw[str(path)] = dict(bytes=path.stat().st_size, sha256=retainer.file_digest([path]))
(destination / 'runtime_artifact_manifest.json').write_text(json.dumps(raw, indent=2) + '\n')
print(json.dumps(dict(retained_episodes=len(rows), raw_artifacts=len(raw), source=str(source))), flush=True)
