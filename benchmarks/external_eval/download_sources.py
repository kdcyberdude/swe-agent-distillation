"""Step 2a: download pinned public SWE-style dataset shards (revision-locked) with sha256 receipts.

python3 benchmarks/external_eval/download_sources.py --out /alex/gemma_swe_artifacts/external_eval_20261123/sources
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

SOURCES = {
    'nebius/SWE-rebench': ('89cdfbab4ab1bd8f5a658bb212d1b63624f4f881', [
        'README.md', 'data/test-00000-of-00002.parquet', 'data/test-00001-of-00002.parquet',
        'data/filtered-00000-of-00001.parquet']),
    'nebius/SWE-rebench-leaderboard': ('34d5a58864acf91613740a09ec5d205228dcfa39', ['README.md'] + [
        f'data/{m}-00000-of-00001.parquet' for m in (
            '2025_01', '2025_02', '2025_03', '2025_04', '2025_05', '2025_06', '2025_07', '2025_08',
            '2025_09', '2025_10', '2025_11', '2025_12', '2026_01', '2026_02', '2026_03')]),
    'nebius/SWE-rebench-V2': ('d7608f017a29ab256400ad4b73d5248d97204966', [
        'README.md', 'data/train-00000-of-00001.parquet']),
    'nebius/SWE-bench-extra': ('11dcbfb30e19552df2a2f8030bd764adc95c92a5', [
        'README.md', 'data/train-00000-of-00001.parquet']),
    'SWE-Gym/SWE-Gym': ('bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb', [
        'README.md', 'data/train-00000-of-00001.parquet']),
}

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
receipt = {}
for dataset, (rev, files) in SOURCES.items():
    for name in files:
        dest = args.out / f"{dataset.replace('/', '__')}@{rev}" / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f'https://huggingface.co/datasets/{dataset}/resolve/{rev}/{name}'
            tmp = dest.with_suffix(dest.suffix + '.part')
            with urllib.request.urlopen(url, timeout=600) as r, tmp.open('wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
        receipt[f'{dataset}@{rev}/{name}'] = hashlib.sha256(dest.read_bytes()).hexdigest()
        print('ok', dataset, name, flush=True)
(args.out / 'sources.json').write_text(json.dumps(receipt, indent=1) + '\n')
