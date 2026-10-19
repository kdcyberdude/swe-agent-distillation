"""Reuse a closed native control without accepting model or gate changes."""
from pathlib import Path
import pytest
import large_sft_quality_variant_pair as variant
from test_large_sft_quality_variant_pair import pair, pin


def test_current_control_selector_with_existing_rss_helper(tmp_path):
    native,candidate=pair(tmp_path)
    runner=Path(variant.__file__).with_name('large_sft_run.py')
    current=runner.read_text()
    control=current.replace(variant.ENUM_AFTER,variant.ENUM_CONTROL).replace(variant.NATIVE_PACK_MAP,'')
    assert variant.RSS_HELPER in control
    pin(native,runner,control.encode());pin(candidate,runner,current.encode())
    candidate['plan']['attention']='native_pack'
    report=variant.compare(native,candidate)
    assert report['short_endpoint_passed']
    for rank in candidate['ranks']:rank['rows'][1]['adapter_grad_norm']*=1.1
    assert not variant.compare(native,candidate)['short_endpoint_passed']


def test_only_known_offline_reader_can_change(tmp_path,monkeypatch):
    native,candidate=pair(tmp_path)
    reader=Path(variant.__file__)
    pin(native,reader,b'known prior offline comparison helper')
    monkeypatch.setattr(variant,'CONTROL_READER_SHA',native['source_sha256'][str(reader)])
    audit=variant.source_compatibility(native,candidate)
    assert len(audit['comparison_helper_changes'])==1
    pin(native,reader,b'unrecognized helper')
    with pytest.raises(ValueError,match='common Python'):
        variant.source_compatibility(native,candidate)


def test_current_selector_does_not_allow_optimizer_edit(tmp_path):
    native,candidate=pair(tmp_path)
    runner=Path(variant.__file__).with_name('large_sft_run.py')
    current=runner.read_text()
    control=current.replace(variant.ENUM_AFTER,variant.ENUM_CONTROL).replace(variant.NATIVE_PACK_MAP,'')
    pin(native,runner,control.encode())
    changed=current.replace('learning_rate"] == 1e-5','learning_rate"] == 2e-5')
    assert changed!=current
    pin(candidate,runner,changed.encode())
    with pytest.raises(ValueError,match='beyond exact'):
        variant.source_compatibility(native,candidate)
