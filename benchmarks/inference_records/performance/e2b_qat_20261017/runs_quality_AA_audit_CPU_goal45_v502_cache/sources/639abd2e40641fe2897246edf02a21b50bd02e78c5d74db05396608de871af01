"""Reject altered or incomplete native-counter evidence before quality promotion."""
import json
from pathlib import Path

import pytest

from gpu_queue import UUIDS
from inference_adk_quality_energy import bounds
import inference_adk_qat_mtp1_quality_energy_audit as audit


def fixture(path):
    directory = path/'whole_job_energy';directory.mkdir()
    samples = [dict(before=a, after=b, snapshot=dict(millijoules={u:v for u in UUIDS}))
        for (a,b),v in zip([(0.,1.),(3.,4.),(8.,9.),(11.,12.)], [0,10000,110000,120000], strict=True)]
    result = bounds(samples, 2., 10., UUIDS)
    result.update(samples=samples, start_monotonic=2., end_monotonic=10.,
                  source_sha256='a'*64, controller_completed=True, error_type=None)
    (directory/'energy.json').write_text(json.dumps(result))
    (directory/'counter_samples.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
    source = str(audit.ROOT/'benchmarks/training_perf/inference_adk_quality_energy.py')
    (path/'job.json').write_text(json.dumps(dict(source_sha256={source:'a'*64})))
    (path/'receipt.json').write_text(json.dumps(dict(wall_seconds=14.)))
    return directory


def test_rederive_reported_counter_bounds_from_raw_samples(tmp_path):
    fixture(tmp_path)
    result = audit.audit_energy(tmp_path)
    assert result['seconds'] == 8 and result['lower_joules'] == 600 and result['upper_joules'] == 720


@pytest.mark.parametrize('bad', ['source','raw_sample','incomplete_child'])
def test_altered_source_or_sample_and_incomplete_child_cannot_qualify(tmp_path, bad):
    directory = fixture(tmp_path)
    report = json.loads((directory/'energy.json').read_text())
    if bad == 'source':report['source_sha256'] = 'b'*64
    elif bad == 'incomplete_child':report['controller_completed'] = False
    else:
        samples = [json.loads(line) for line in (directory/'counter_samples.jsonl').read_text().splitlines()]
        samples[2]['snapshot']['millijoules'][UUIDS[0]] += 1
        (directory/'counter_samples.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
    (directory/'energy.json').write_text(json.dumps(report))
    with pytest.raises(AssertionError):audit.audit_energy(tmp_path)
