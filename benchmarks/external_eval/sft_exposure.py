"""Collect repositories and task ids already used for local SFT, so the eval set stays disjoint.

python3 benchmarks/external_eval/sft_exposure.py --data /home/kd/Desktop/proj/gemma_swe/data \
  --out /alex/gemma_swe_artifacts/external_eval_20261123/work/sft_exposure.json
"""
import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
repos, ids, files = set(), set(), []
for name in ('sft_seed/epoch_000.jsonl', 'sft_category_lora/all_train.jsonl', 'sft_category_lora/all_validation.jsonl'):
    path = args.data / name
    if path.exists():
        files.append(name)
        for line in path.open():
            source = json.loads(line)['source']
            repos.add(source['repo'])
            ids.add(source['instance_id'])
catalog = args.data / 'sft_category_lora/catalog.csv'
if catalog.exists():
    files.append('sft_category_lora/catalog.csv')
    for row in csv.DictReader(catalog.open()):
        repos.add(row['repo'])
        ids.add(row['instance_id'])
args.out.write_text(json.dumps(dict(files=files, repos=sorted(repos), instance_ids=sorted(ids)), indent=1) + '\n')
print(len(repos), 'repos', len(ids), 'tasks')
