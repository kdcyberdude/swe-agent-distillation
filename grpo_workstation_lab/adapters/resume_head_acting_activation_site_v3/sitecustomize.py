"""Bind the unchanged base head and finish hooks to an exact fresh root manifest."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import stat


def _base_manifest_scope():
    lab = Path(__file__).resolve().parents[2]
    path = Path(os.environ['GRPO_LAB_CURRENT_HEAD_MANIFEST']).resolve()
    manifest = json.loads(path.read_text())
    identity = manifest['id']
    assert re.fullmatch(r'RESUMHEADBASE[A-Z0-9]{1,48}', identity)
    root = lab / 'experiments' / identity
    assert path == root / 'manifest.json' and manifest['actor_manifest_kind'] == 'resum_native_current_head_base_actor_v3'
    assert manifest.get('root_authorized_once') is True and manifest['current_head_capture_enabled'] is True
    assert manifest['current_head_capture']['policy_version'] == 'base'
    unit = 'grpo-lab-' + identity.lower() + '.service'
    assert manifest['unit'] == unit and unit in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID')
    info = root.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
    for relative, key in (('imports', 'GRPO_LAB_V2_IMPORT_DIR'), ('capture', 'GRPO_LAB_CAPTURE_DIR'), ('resident', 'GRPO_LAB_V2_RESIDENT_DIR')):
        assert os.environ[key] == str(root / relative)
    for source in (Path(__file__).resolve(), lab / 'orchestration/resume_head_acting_actor_parent_v3.py'):
        assert manifest['source_sha256'][str(source.relative_to(lab.parent))] == hashlib.sha256(source.read_bytes()).hexdigest()
    return root


baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
roots = installs = 0


class BaseNamespaceActivation(ast.NodeTransformer):
    def visit_Assign(self, node):
        global roots
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'root':
            node.value = ast.parse('_base_manifest_scope()', mode='eval').body
            roots += 1
        return self.generic_visit(node)

    def visit_Try(self, node):
        global installs
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'hook.ResidentGuardError':
                node.body[index + 1:index + 1] = ast.parse(
                    'from native_current_head_capture_v1 import install as install_current_head\ninstall_current_head()\n'
                    'from native_current_head_scheduler_finish_v1 import install as install_scheduler_finish\ninstall_scheduler_finish()').body
                installs += 1
                break
        return self.generic_visit(node)


tree = BaseNamespaceActivation().visit(tree)
assert roots == installs == 1, 'Exact root and V5/32k/head/finish activation boundaries required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
