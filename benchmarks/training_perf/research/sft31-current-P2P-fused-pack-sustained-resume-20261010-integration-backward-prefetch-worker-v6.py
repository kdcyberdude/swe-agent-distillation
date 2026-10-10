"""V6 earns the exact guarded binding transition; frozen V5 math retained."""
import hashlib
import importlib.util
import inspect
from pathlib import Path

_v6_here=Path(__file__).resolve().parent
_v6_prefix='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v6_path=_v6_here/(_v6_prefix+'worker-v5.py')
if hashlib.sha256(_v6_path.read_bytes()).hexdigest()!='6524d0097b06bc3918f0baeff874f972e040858e52961d9980756c60521d905c':
    raise ValueError('Frozen source-rejected V5 provider')
_v6_spec=importlib.util.spec_from_file_location('frozen_source_rejected_backward_V5',_v6_path)
_v5=importlib.util.module_from_spec(_v6_spec);_v6_spec.loader.exec_module(_v5)
validate_mount_transition=_v5.validate_mount_transition
_mount_refs,_mount_pinned=_v5._mount_refs,_v5._mount_pinned
_backward_refs,_bw_component=_v5._backward_refs,_v5._bw_component
_bw_old=_v5._bw_old
_backward_build_binding=_v5._backward_build_binding
_v6_source=_v5.seams.change(_v5._bw_source,(
    ("f'prepare-{mode}-v5.json'","f'prepare-{mode}-v6.json'"),
    ("f'admitted-{mode}-v5.json'","f'admitted-{mode}-v6.json'"),
    ("PREFIX + 'controller-v5.py'","PREFIX + 'controller-v6.py'"),
    ("'checkpoint_identity', 'checkpoint_mount_prerequisites', 'backward_prefetch_prerequisites'))",
     "'checkpoint_identity', 'checkpoint_mount_prerequisites', 'backward_prefetch_prerequisites', 'layer_sharded_binding'))")))
exec(compile(_v6_source,__file__+':whole_V5_earned_binding_inverse','exec'),globals())
_v6_guard=_v5.seams.change(inspect.getsource(_v5.validate_backward_transition),((
    "| {'backward_prefetch_prerequisites'}","| {'backward_prefetch_prerequisites','layer_sharded_binding'}"),))
exec(compile(_v6_guard,__file__+':exact_earned_binding_guard_inverse','exec'),globals())
