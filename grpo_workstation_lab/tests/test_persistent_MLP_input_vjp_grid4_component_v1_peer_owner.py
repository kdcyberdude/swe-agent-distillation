"""Rebind real owner-entry negatives to the fresh grid4 namespace; CPU only."""
import ast
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import test_kv_accumulator8767_BCB_v1_peer_owner as fixture
import persistent_MLP_input_vjp_grid4_component_v1 as component
import launch_persistent_MLP_input_vjp_grid4_component_parent_v1 as parent

tree = ast.parse(Path(fixture.__file__).read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PeerOwner')
node.name = 'PeerGrid4Owner'
changes = {'packet': 0, 'port': 0, 'generated_globals': 0}
for value in ast.walk(node):
    if isinstance(value, ast.Constant) and value.value == 'bc1dd7622f42a26fa43c8107f0fc8db90d25b77065f680021d75584bc62598c0':
        value.value = 'be300a7fec37e27fa936f995ce5841554e39cfe1e15ba4a4574b057ddcd98571'; changes['packet'] += 1
    elif isinstance(value, ast.Constant) and value.value == '--master-port=29809':
        value.value = '--master-port=29816'; changes['port'] += 1
    elif isinstance(value, ast.Call) and ast.unparse(value) == "patch.object(component, 'execution_gate', self.gate)":
        replacement = ast.parse('patch.dict(component.run_component.__globals__, execution_gate=self.gate)', mode='eval').body
        value.func, value.args, value.keywords = replacement.func, replacement.args, replacement.keywords
        changes['generated_globals'] += 1
if changes != {'packet': 1, 'port': 1, 'generated_globals': 1}: raise RuntimeError('Only exact new packet/port/generated-fixture bindings allowed')
scope = {**fixture.__dict__, 'component': component, 'parent': parent}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__, 'exec'), scope)
PeerGrid4Owner = scope['PeerGrid4Owner']
