"""Bind the reused real owner fixture to this fresh persistent caller."""
import ast
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import test_kv_accumulator8767_BCB_v1_peer_owner as fixture
import persistent_MLP_input_vjp_component_v1 as component
import launch_persistent_MLP_input_vjp_component_parent_v1 as parent

source = ast.parse(Path(fixture.__file__).read_text())
cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'PeerOwner')
cls.name = 'PeerPersistentOwner'
changes = {'packet': 0, 'port': 0}
for node in ast.walk(cls):
    if isinstance(node, ast.Constant) and node.value == 'bc1dd7622f42a26fa43c8107f0fc8db90d25b77065f680021d75584bc62598c0':
        node.value = '5571fc8862bcde6de1fdcd0cb53a624ff604a7008ef778a991aa06eeca3d2bbf'; changes['packet'] += 1
    elif isinstance(node, ast.Constant) and node.value == '--master-port=29809':
        node.value = '--master-port=29812'; changes['port'] += 1
if changes != {'packet': 1, 'port': 1}: raise RuntimeError('Only new packet/port fixture bindings may differ')
_scope = {**fixture.__dict__, 'component': component, 'parent': parent}
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), __file__, 'exec'), _scope)
PeerPersistentOwner = _scope['PeerPersistentOwner']
