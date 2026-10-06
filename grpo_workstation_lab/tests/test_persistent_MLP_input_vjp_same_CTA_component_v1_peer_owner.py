"""Reuse real pre-CUDA owner entry refusals for the fresh same-CTA caller."""
import ast
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import test_kv_accumulator8767_BCB_v1_peer_owner as fixture
import persistent_MLP_input_vjp_same_CTA_component_v1 as component
import launch_persistent_MLP_input_vjp_same_CTA_component_parent_v1 as parent

tree = ast.parse(Path(fixture.__file__).read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PeerOwner')
node.name = 'PeerSameCTAOwner'
changes = {'packet': 0, 'port': 0, 'generated_globals': 0}
for value in ast.walk(node):
    if isinstance(value, ast.Constant) and value.value == 'bc1dd7622f42a26fa43c8107f0fc8db90d25b77065f680021d75584bc62598c0':
        value.value = '1acec143373c8160fc3957cf32a4896f2c1e832896fb87e02fbd9979533cbd3e'
        changes['packet'] += 1
    elif isinstance(value, ast.Constant) and value.value == '--master-port=29809':
        value.value = '--master-port=29817'
        changes['port'] += 1
    elif isinstance(value, ast.Call) and ast.unparse(value) == "patch.object(component, 'execution_gate', self.gate)":
        replacement = ast.parse('patch.dict(component.run_component.__globals__, execution_gate=self.gate)', mode='eval').body
        value.func, value.args, value.keywords = replacement.func, replacement.args, replacement.keywords
        changes['generated_globals'] += 1
if changes != {'packet': 1, 'port': 1, 'generated_globals': 1}:
    raise RuntimeError('Only exact fresh packet/port/generated-fixture bindings allowed')
scope = {**fixture.__dict__, 'component': component, 'parent': parent}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__, 'exec'), scope)
PeerSameCTAOwner = scope['PeerSameCTAOwner']
