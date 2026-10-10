"""V7 installs the exact earned reverse guard before the original CLI entry."""
import ast
import hashlib
import importlib.util
from pathlib import Path

_v7_here = Path(__file__).resolve().parent
_v7_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v7_path = _v7_here / (_v7_prefix + 'worker-v6.py')
if hashlib.sha256(_v7_path.read_bytes()).hexdigest() != 'eb5900c9518fece7fefff3596051ee1c7da4af59bf36dbccd9ebeef3bbd69251':
    raise ValueError('Frozen failed-launch V6 source')
_v7_spec = importlib.util.spec_from_file_location('private_failed_launch_V6_definitions', _v7_path)
_v6 = importlib.util.module_from_spec(_v7_spec)
_v7_spec.loader.exec_module(_v6)
for _name, _value in vars(_v6).items():
    if not _name.startswith('__'):
        globals()[_name] = _value
_v7_source = _v6.seams.change(_v6._v6_source, (
    ("f'prepare-{mode}-v6.json'", "f'prepare-{mode}-v7.json'"),
    ("f'admitted-{mode}-v6.json'", "f'admitted-{mode}-v7.json'"),
    ("PREFIX + 'controller-v6.py'", "PREFIX + 'controller-v7.py'")))
_v7_tree = ast.parse(_v7_source)
_v7_last = _v7_tree.body[-1]
if not isinstance(_v7_last, ast.If) or ast.unparse(_v7_last.test) != "__name__ == '__main__'":
    raise ValueError('Exact original inline CLI guard')
_v7_entry = ast.get_source_segment(_v7_source, _v7_last)
_v7_definitions = _v6.seams.change(_v7_source, ((_v7_entry,
    '# Original inline CLI deferred until the exact earned reverse guard is installed.'),))
exec(compile(_v7_definitions, __file__ + ':whole_V6_deferred_entry_inverse', 'exec'), globals())
exec(compile(_v6._v6_guard, __file__ + ':unchanged_earned_reverse_guard', 'exec'), globals())
exec(compile(_v7_entry, __file__ + ':deferred_original_CLI', 'exec'), globals())
