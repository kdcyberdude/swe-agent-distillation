"""Retain four pinned upstream source files for static consumer-GPU eligibility review."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/fa4_consumer_source_v264')


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent':'gemma-swe-static-source-review'}), timeout=15) as reply:
        payload = reply.read(1_000_001)
    if len(payload) > 1_000_000:
        raise ValueError('Source response exceeds the declared one-megabyte limit')
    return payload


if __name__ == '__main__':
    commit_url = 'https://api.github.com/repos/Dao-AILab/flash-attention/commits/main'
    commit_bytes = fetch(commit_url)
    commit = json.loads(commit_bytes)['sha']
    assert len(commit) == 40 and all(char in '0123456789abcdef' for char in commit)
    DEST.mkdir(exist_ok=False)
    (DEST/'commit.json').write_bytes(commit_bytes)
    files = []
    for name in ('flash_fwd_sm120.py', 'interface.py', 'flash_fwd.py', 'pyproject.toml'):
        url = f'https://raw.githubusercontent.com/Dao-AILab/flash-attention/{commit}/flash_attn/cute/{name}'
        payload = fetch(url)
        target = DEST/name
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        files.append(dict(url=url, path=str(target), bytes=len(payload), sha256=digest))
    result = dict(completed=True, commit=commit, commit_url=commit_url,
        commit_metadata_sha256=hashlib.sha256(commit_bytes).hexdigest(), files=files,
        scope='Pinned source download and byte readback only. No imports, installation, CUDA, '
            'model/data access or runtime support/performance/quality claim.')
    for path in (DEST/'receipt.json', HERE/'receipt.json'):
        with path.open('x') as stream:
            stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(commit=commit, files=len(files), bytes=sum(row['bytes'] for row in files))))
