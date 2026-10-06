"""Exact ordinary 5090 actor successor with independent current head capture."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import resume_acting_actor_parent_v2 as baseline

for name, value in baseline.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = 'RESUMHEADACTING5090V1'
UNIT = 'grpo-lab-resumheadacting5090v1.service'
OUT = LAB / 'experiments' / IDENT
TMP = Path(f'/tmp/rsgh5090v1-u{os.getuid()}')
SITE = LAB / 'adapters/resume_head_acting_activation_site_v1'
POLICY_CHECKPOINT = 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'
HEAD_CONTRACT = {'enabled': True, 'density_basis': 'shared_native_backbone_independent_current_head',
    'policy_version': 'base', 'policy_alias': MODEL.name, 'policy_checkpoint': POLICY_CHECKPOINT,
    'base_checkpoint_sha256': '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20',
    'single_update_only': True, 'combined_token_ceiling': 32768}


def successor_literal(value):
    if value == '8032':
        return '8035'
    if value == 8032:
        return 8035
    if value == (2, 3, 4):
        return (0, 1, 5)
    if value == '2,3,4':
        return '0,1,5'
    return value


for name, value in baseline.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is baseline.__dict__:
        code = value.__code__.replace(co_consts=tuple(successor_literal(item) for item in value.__code__.co_consts))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_baseline_build = build


def build():
    manifest = _baseline_build()
    paths = [Path(baseline.__file__), baseline.SITE / 'sitecustomize.py',
        LAB / 'adapters/native_current_head_capture_v1.py', LAB / 'adapters/native_current_head_verify_v1.py',
        LAB / 'adapters/native_current_density_probe_v1.py', LAB / 'adapters/fresh_grounded_K6_common_v1.py',
        LAB / 'adapters/vllm30_v2_capture_tap_v2.py', LAB / 'adapters/vllm30_capture_tap_v1.py',
        LAB / 'adapters/live_sampler_binding_v1.py', LAB / 'adapters/live_sampler_binding_v2.py',
        LAB / 'adapters/live_sampler_density_capture_v1.py', LAB / 'adapters/vllm30_v2_natural4_warmup_v1.py',
        LAB / 'reports/native_current_head_v1_CPU_candidate.json',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py']
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(root_authorized_once=True, current_head_capture=dict(HEAD_CONTRACT),
        scope='Ordinary neutral all3PP base acting with shared native logits and independent CURRENT head scoring for one unchanged-policy update.',
        current_head_capture_enabled=True, current_native_all_group_parity_qualified=False,
        optimizer_admission=False)
    return manifest


# Preserve the working worker body; only add the opt-in manifest environment.
_tree = ast.parse(inspect.getsource(baseline.worker))
_added = 0
for index, node in enumerate(_tree.body[0].body):
    if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == 'ownership.create'
        and ast.unparse(node.value.args[0]) == "OUT / 'server_config.json'"):
        _tree.body[0].body.insert(index, ast.parse(
            "assert manifest.get('root_authorized_once') is True and manifest['current_head_capture'] == HEAD_CONTRACT").body[0])
        _tree.body[0].body.insert(index + 1, ast.parse(
            "env['GRPO_LAB_CURRENT_HEAD_MANIFEST'] = str(OUT / 'manifest.json')").body[0])
        _added += 1
        break
assert _added == 1, 'Exact baseline server configuration insertion required'
class WorkerNamespace(ast.NodeTransformer):
    def visit_Constant(self, node):
        node.value = successor_literal(node.value)
        return node
    def visit_List(self, node):
        if all(isinstance(item, ast.Constant) for item in node.elts) and [item.value for item in node.elts] == [2, 3, 4]:
            node.elts = [ast.Constant(value) for value in (0, 1, 5)]
        return self.generic_visit(node)
exec(compile(ast.fix_missing_locations(WorkerNamespace().visit(_tree)), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
