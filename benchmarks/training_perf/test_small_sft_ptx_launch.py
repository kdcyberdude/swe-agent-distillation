"""PTX one-, two- and three-dimensional declarations keep their exact meaning."""
import pytest

from benchmarks.training_perf.small_sft_ptx_launch import block_shape


@pytest.mark.parametrize('text,expected',[
    ('.reqntid 128',('reqntid',(128,1,1))),
    ('.reqntid 128, 1',('reqntid',(128,1,1))),
    ('\t.reqntid 128, 1, 1\n',('reqntid',(128,1,1))),
    ('.reqntid 256',('reqntid',(256,1,1))),
    ('.reqntid 128, 2',('reqntid',(128,2,1))),
    ('.maxntid 128',('maxntid',(128,1,1))),
])
def test_declared_dimensions(text,expected):
    assert block_shape(text)==expected


@pytest.mark.parametrize('text',('no declaration','.reqntid 128\n.reqntid 128'))
def test_missing_or_ambiguous_declaration_rejected(text):
    with pytest.raises(ValueError):block_shape(text)
