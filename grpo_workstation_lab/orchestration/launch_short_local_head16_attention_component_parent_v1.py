"""Bounded ROOT-only short head16 component; existing owner/lease guards."""
import ast
import inspect
import textwrap
from pathlib import Path
from types import FunctionType

import launch_local_head8_attention_component_parent_v1 as inherited
import short_local_head16_attention_component_v1 as probe

for _name, _value in vars(inherited).items():
    if not _name.startswith('__') and _name != 'probe':
        globals()[_name] = (FunctionType(_value.__code__, globals(), _value.__name__,
            _value.__defaults__, _value.__closure__) if isinstance(_value, FunctionType)
            and _value.__globals__ is vars(inherited) else _value)
PACKET = LAB / 'reports/short_local_head16_attention_component_v1_CPU_candidate.json'
DEFAULT_ID = 'SHORTLOCALHEAD16ATTENTION5090V1'
CPU_CHECKS = 7

_build_tree = ast.parse(textwrap.dedent(inspect.getsource(inherited.build)))
_build_tree.body[0].name = '_inherited_build'
_changes = 0
for _node in ast.walk(_build_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'LOCALHEAD8ATTENTION[A-Z0-9]{1,40}':
        _node.value = 'SHORTLOCALHEAD16ATTENTION[A-Z0-9]{1,40}'; _changes += 1
    if isinstance(_node, ast.Constant) and _node.value == 'root_local_head8_attention_component_v1':
        _node.value = 'root_short_local_head16_attention_component_v1'; _changes += 1
if _changes != 2:
    raise ValueError('Exact inherited component identity boundaries changed')
exec(compile(ast.fix_missing_locations(_build_tree), __file__, 'exec'), globals())


def build(identity=DEFAULT_ID, gpu_index=0, port=29822, include_packet=False):
    manifest = _inherited_build(identity, gpu_index, port, include_packet=False)
    manifest['resource_request']['disk_output_quota_gib'] = 2
    manifest['command'].insert(2, 'CUBLAS_WORKSPACE_CONFIG=:4096:8')
    # Preserve both complete inherited source closures and bind the new leaves.
    for packet_path in (inherited.PACKET, LAB / 'reports/gemma_short_local_head8_attention_v1_CPU_candidate.json'):
        for relative, digest in controls.load(packet_path)['source_sha256'].items():
            controls.require(p.sha(ROOT / relative) == digest, 'Inherited sealed component source changed: ' + relative)
            manifest['source_sha256'][relative] = digest
        manifest['source_sha256'][str(packet_path.relative_to(ROOT))] = p.sha(packet_path)
    import gemma_short_local_head16_attention_v1 as backend
    import safetensors.torch as tensor_io
    paths = (Path(__file__).resolve(), Path(probe.__file__).resolve(), Path(backend.__file__).resolve(),
        Path(tensor_io.__file__).resolve(), LAB / 'tests/test_short_local_head16_attention_component_v1.py',
        LAB / 'reports/gemma_short_local_head8_attention_v1_independent_source_review.json')
    for path in paths:
        manifest['source_sha256'][str(path.relative_to(ROOT))] = p.sha(path)
    if include_packet:
        packet = controls.load(PACKET)
        controls.require(packet['source_sha256'] == manifest['source_sha256']
            and packet['CPU_checks_passed'] == CPU_CHECKS and packet['CUDA_initialized'] is False,
            'Exact sealed short head16 CPU packet required')
        manifest['source_sha256'][str(PACKET.relative_to(ROOT))] = p.sha(PACKET)
    return manifest


_main_tree = ast.parse(textwrap.dedent(inspect.getsource(inherited.main)))
_port_changes = 0
for _node in ast.walk(_main_tree):
    if isinstance(_node, ast.keyword) and _node.arg == 'default' and isinstance(_node.value, ast.Constant) and _node.value.value == 29821:
        _node.value.value = 29822; _port_changes += 1
if _port_changes != 1:
    raise ValueError('Exact inherited component CLI port boundary changed')
exec(compile(ast.fix_missing_locations(_main_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
