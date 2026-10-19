"""UUID formatting must preserve the exact physical GPU identity."""
import pytest

from small_sft_residual_rms_probe import device_uuid,UUIDS


@pytest.mark.parametrize('prefix',['','GPU-'])
def test_torch_and_nvidia_formats_match(prefix):
    assert device_uuid(prefix+UUIDS[0].removeprefix('GPU-').upper())==UUIDS[0]


def test_different_device_remains_different():
    assert device_uuid(UUIDS[2])!=UUIDS[0]


def test_malformed_uuid_is_rejected():
    with pytest.raises(ValueError):device_uuid('unknown-device')
