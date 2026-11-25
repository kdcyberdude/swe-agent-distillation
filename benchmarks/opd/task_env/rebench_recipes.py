"""Install recipes of published-image tasks, from the pinned SWE-rebench shards (install_config only).

build_env.py rebuilds these tasks on the shared `openswe-python-X.Y` bases instead of pulling their
published images (about 1.9 GB unique each). Only the `instance_id` and `install_config` columns are read; the
output (ENV/rebuild_recipes.jsonl) is a build input and never reaches the actor.

    uv run --no-project --isolated --with 'pyarrow>=18' python benchmarks/opd/task_env/rebench_recipes.py
"""
import glob
import json
from pathlib import Path

import pyarrow.parquet as pq

SOURCES = Path('/alex/gemma_swe_artifacts/external_eval_20261123/sources')
SHARDS = ('nebius__SWE-rebench-leaderboard@*/data/20*.parquet', 'nebius__SWE-rebench@*/data/test-*.parquet',
          'nebius__SWE-rebench-V2@*/data/*.parquet')  # The first shard with a task's id wins.
CANDIDATES = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/candidates.jsonl')
OUT = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/env/rebuild_recipes.jsonl')


def main():
    wanted = {}
    for line in CANDIDATES.read_text().splitlines():
        row = json.loads(line)
        if row.get('env_recipe') == 'published_image':
            wanted[row['instance_id']] = row['task_id']
    found = {}
    for pattern in SHARDS:
        for path in sorted(glob.glob(str(SOURCES / pattern))):
            table = pq.read_table(path, columns=['instance_id', 'install_config'])
            for row in table.to_pylist():
                if row['instance_id'] in wanted and row['instance_id'] not in found and row['install_config']:
                    found[row['instance_id']] = dict(task_id=wanted[row['instance_id']], instance_id=row['instance_id'],
                                                     shard=str(Path(path).relative_to(SOURCES)),
                                                     install_config=row['install_config'])
    tmp = OUT.with_suffix('.part')
    tmp.write_text(''.join(json.dumps(row, default=str) + '\n' for row in found.values()))
    tmp.rename(OUT)
    print(json.dumps(dict(published=len(wanted), with_recipe=len(found))))


if __name__ == '__main__':
    main()
