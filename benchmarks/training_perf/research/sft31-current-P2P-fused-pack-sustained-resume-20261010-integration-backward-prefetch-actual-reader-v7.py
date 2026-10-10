"""Default-off name/pin successor of the frozen original-six BW V6 reader."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
PREDECESSOR = H / (PREFIX + 'actual-reader-v6.py')
PREDECESSOR_SHA = 'ca036d345071ebdb6ab12bc045d7cb7f4a842ccc53703f6575266c5a1abd8c45'
_raw = PREDECESSOR.read_bytes()
assert hashlib.sha256(_raw).hexdigest() == PREDECESSOR_SHA, 'Frozen BW V6 reader source'
_original = _raw.decode()
_source = _original
_pins = (
    ('eb5900c9518fece7fefff3596051ee1c7da4af59bf36dbccd9ebeef3bbd69251', '7fb5602e6cb2aaf41bacffc0b10fefbd8d45f162fc1c7026b6dd948b791dfb32'),
    ('989597720e844ef978034747941a242c84cad837fd4ba3b1cc89608d74442584', '0a28052b0bbefce9cd46a74c94e829adfc8197f6b87578af0cccc6b3d200f6fd'),
    ('8bc1bf172fbe68303d345c316f3fc1e9ebc309254b40c7c50b2871496fa2357b', 'e79ece060c522a498e51093b6f129eb5b38c81026007dde5a49b20fd18ab719a'),
    ('78e7be2ddbd4fd5d20f852f6fce50c11b7591c03232550a81b425d858a5e2cb1', 'e75a3523c323672494cdb4ab33ee767b956dd3e35ad1780bafd749fb9c724d3d'))
for _before, _after in _pins:
    assert _source.count(_before) == 1 and _source.count(_after) == 0, 'One exact V7 source pin'
    _source = _source.replace(_before, _after, 1)
assert '-v7' not in _source and '_v7' not in _source, 'Fresh V7 names'
_source = _source.replace('-v6', '-v7').replace('_v6', '_v7')
_inverse = _source.replace('-v7', '-v6').replace('_v7', '_v6')
for _before, _after in reversed(_pins):
    _inverse = _inverse.replace(_after, _before, 1)
assert _inverse == _original, 'Whole frozen V6 reader inverse; only names and four pins change'
ast.parse(_source)
_provider = ModuleType('private_BW_original6_reader_V7')
_provider.__file__ = __file__
exec(compile(_source, __file__ + ':whole_V6_reader_name_pin_inverse', 'exec'), vars(_provider))
_load = _provider.load


def load():
    reader, provider = _load()
    reader._provider_bytes += len(_raw) + Path(__file__).stat().st_size
    return reader, provider


_provider.load = load
for _name, _value in vars(_provider).items():
    if not _name.startswith('__') and _name != 'load':
        globals()[_name] = _value

if __name__ == '__main__':
    main()
