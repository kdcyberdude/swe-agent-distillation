import copy
import hashlib
from pathlib import Path
import shutil

import pytest

import large_sft_quality_pair as original
import large_sft_quality_variant_pair as variant
from test_large_sft_quality_pair import make_closed_job


def pin(run, path, data):
    digest = hashlib.sha256(data).hexdigest()
    (Path(run['job']) / 'sources' / digest).write_bytes(data)
    run['source_sha256'][str(path)] = digest


def pair(tmp_path):
    native = original.load_job(make_closed_job(tmp_path), 'native')
    candidate = copy.deepcopy(native)
    directory = tmp_path / 'candidate'
    shutil.copytree(native['job'], directory)
    candidate['job'] = str(directory)
    candidate['plan']['attention'] = 'fast512'
    here = Path(variant.__file__).parent
    text = (here / 'large_sft_run.py').read_text()
    if variant.RSS_HELPER in text:
        text = text.replace(variant.RSS_HELPER, '').replace(variant.RSS_AFTER, variant.RSS_BEFORE)
    for before, after in reversed(variant.EXPECTED_SOURCE):
        text = text.replace(after, before)
    source = text.encode()
    # Existing native runner is frozen at the four original selectors.
    assert variant.ENUM_BEFORE.encode() in source
    pin(native, here / 'large_sft_run.py', source)
    pin(candidate, here / 'large_sft_run.py', variant.add_selectors(source.decode()).encode())
    pin(candidate, Path(variant.__file__), Path(variant.__file__).read_bytes())
    return native, candidate


def test_exact_selector_additions_preserve_quality_and_training_gates(tmp_path):
    native, candidate = pair(tmp_path)
    report = variant.compare(native, candidate)
    assert report['short_endpoint_passed']
    assert report['candidate_attention'] == 'fast512'
    assert report['audited_source_compatibility']['archived_bytes_verified']
    assert len(report['audited_source_compatibility']['runner_selector_changes']) == 1
    assert not report['training_quality_qualified']
    for rank in candidate['ranks']:
        rank['rows'][2]['adapter_grad_norm'] *= 1.1
    assert not variant.compare(native, candidate)['short_endpoint_passed']


def test_unchanged_runner_hybrid_candidate_allowed(tmp_path):
    native, candidate = pair(tmp_path)
    candidate['plan']['attention'] = 'hybrid'
    runner = Path(variant.__file__).with_name('large_sft_run.py')
    pin(candidate, runner, (Path(native['job']) / 'sources' / native['source_sha256'][str(runner)]).read_bytes())
    assert variant.compare(native, candidate)['candidate_attention'] == 'hybrid'


def test_reject_unexpected_runner_change(tmp_path):
    native, candidate = pair(tmp_path)
    runner = Path(variant.__file__).with_name('large_sft_run.py')
    archived = (Path(native['job']) / 'sources' / native['source_sha256'][str(runner)]).read_text()
    pin(candidate, runner, variant.add_selectors(archived).replace('learning_rate"] == 1e-5', 'learning_rate"] == 2e-5').encode())
    with pytest.raises(ValueError, match='beyond exact'):
        variant.source_compatibility(native, candidate)


def test_reject_common_helper_change(tmp_path):
    native, candidate = pair(tmp_path)
    helper = next(p for p in native['source_sha256'] if p.endswith('.py') and Path(p).name != 'large_sft_run.py')
    pin(candidate, helper, b'changed common helper')
    with pytest.raises(ValueError, match='common Python'):
        variant.source_compatibility(native, candidate)


def test_reject_missing_native_and_unapproved_extra(tmp_path):
    native, candidate = pair(tmp_path)
    path = next(iter(native['source_sha256']))
    del candidate['source_sha256'][path]
    with pytest.raises(ValueError, match='missing native'):
        variant.source_compatibility(native, candidate)
    candidate['source_sha256'][path] = native['source_sha256'][path]
    pin(candidate, Path(variant.__file__).with_name('unrelated.py'), b'unrelated')
    with pytest.raises(ValueError, match='Unexpected candidate-only'):
        variant.source_compatibility(native, candidate)


def test_reject_archived_digest_mutation(tmp_path):
    native, candidate = pair(tmp_path)
    reader = str(Path(variant.__file__))
    (Path(candidate['job']) / 'sources' / candidate['source_sha256'][reader]).write_bytes(b'mutated')
    with pytest.raises(ValueError, match='Archived Python'):
        variant.source_compatibility(native, candidate)
