"""Same six-rank V4 objective; explicit PP1/PP3 proof and V4 resume migration."""
import ast
import copy
from types import FunctionType

import resum_grpo_training_native_value_v4 as frozen

for name, value in frozen.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in frozen.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is frozen.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

import native_current_policy_geometry_dispatch_v1 as capture

SOURCE_RECORD = LAB / 'reports/resum_grpo_training_native_value_v5_PP1_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v5.json'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v5',
    'native_current_policy_witness': 'explicit_PP3_all3_or_PP1_all60_selected_nonzero_adapter_bytes',
    'native_policy_binding_schemas': [1, 2]}
CONTRACT = dict(_BASE_CONTRACT)
_RESUME_COMPATIBILITY = None
_same_contract_resume, _unchanged_update, _unchanged_runtime = verify_resume, update, runtime_contract

_code = independent_head_values.__code__
if _code.co_names.count('native_current_head_policy_verify_v1') != 1:
    raise ValueError('Frozen V4 independent head import boundary changed')
independent_head_values = FunctionType(_code.replace(co_names=tuple(
    'native_current_policy_geometry_dispatch_v1' if name == 'native_current_head_policy_verify_v1' else name
    for name in _code.co_names)), globals())

_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    {'resum_grpo_training_native_value_admissions_v4': 'resum_grpo_training_native_value_admissions_v5',
     'resum_grpo_training_native_value_v4_source_review': 'resum_grpo_training_native_value_v5_source_review'}.get(value, value)
    if isinstance(value, str) else value for value in _parent_admission.__code__.co_consts)), globals())


def verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256):
    metadata = plain_json.loads((path / 'training_state.json').read_text())
    if metadata.get('contract', {}).get('kind') != 'resum_grpo_training_native_value_v4':
        if _RESUME_COMPATIBILITY is not None:
            raise ValueError('V4 compatibility proof cannot be applied to another checkpoint kind')
        return _same_contract_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)
    if _RESUME_COMPATIBILITY is None:
        raise ValueError('V4 to V5 requires explicit --resume-compatibility; no silent contract upgrade')
    from native_value_V4_PP1_resume_compatibility_v1 import verify_compatibility
    verify_compatibility(_RESUME_COMPATIBILITY, path, CONTRACT, SOURCE_RECORD)
    frozen.configure_policy_factory(CONTRACT['policy_factory'])
    return frozen.verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)


def runtime_contract(args):
    compatibility = getattr(args, 'resume_compatibility', None)
    return {**_unchanged_runtime(args), 'resume_compatibility_sha256':
        None if compatibility is None else old.file_sha256(compatibility)}


def update(args):
    global _RESUME_COMPATIBILITY
    _RESUME_COMPATIBILITY = getattr(args, 'resume_compatibility', None)
    if _RESUME_COMPATIBILITY is not None and args.resume is None:
        raise ValueError('Checkpoint compatibility requires the original --resume directory')
    return _unchanged_update(args)


_tree = copy.deepcopy(frozen._native_policy_source_v4._cli_tree)
_added = 0
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.Expr) and ast.unparse(node).startswith("parser.add_argument('--resume',"):
        _tree.body[0].body.insert(index + 1, ast.parse("parser.add_argument('--resume-compatibility', type=Path)").body[0])
        _added += 1
        break
if _added != 1:
    raise ValueError('Exact frozen checkpoint CLI boundary changed')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


if __name__ == '__main__': main()
