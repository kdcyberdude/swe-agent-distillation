import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from deduplicate_inputs import deduplicate


def test_only_identical_input_bytes_are_shared_and_unique_failures_are_retained(tmp_path):
    files = []
    for slot, content in enumerate((b'identical input', b'identical input', b'different input')):
        path = tmp_path / f'swegemma_sandbox_{slot}' / 'tmp' / 'fixture.tgz'
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        files.append(path)
    workspace = tmp_path / 'swegemma_sandbox_0/workspace/fixture.tgz'
    workspace.parent.mkdir()
    workspace.write_bytes(b'identical input')
    before = {p: p.read_bytes() for p in (*files, workspace)}
    dry = deduplicate(tmp_path, tmp_path / 'dry.jsonl')
    assert dry['duplicate_files'] == 1 and not os.path.samefile(files[0], files[1])
    result = deduplicate(tmp_path, tmp_path / 'apply.jsonl', apply=True)
    assert result['duplicate_files'] == result['different_content_kept'] == 1
    assert os.path.samefile(files[0], files[1])
    assert not os.path.samefile(files[0], files[2]) and not os.path.samefile(files[0], workspace)
    assert {p: p.read_bytes() for p in before} == before
    record = json.loads((tmp_path / 'apply.jsonl').read_text().splitlines()[0])
    assert record['sha256'] and record['original']['mtime_ns']
