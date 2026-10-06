"""Updated epoch namespace comes only from the exact private root manifest."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import stat


def _updated_manifest_scope():
    lab = Path(__file__).resolve().parents[2]
    path = Path(os.environ['GRPO_LAB_CURRENT_HEAD_MANIFEST']).resolve()
    manifest = json.loads(path.read_text())
    identity = manifest['id']
    assert re.fullmatch(r'RESUMHEADUPDATED[A-Z0-9]{1,48}', identity)
    root = lab / 'experiments' / identity
    assert path == root / 'manifest.json' and manifest['actor_manifest_kind'] == 'resum_native_current_head_updated_actor_v2'
    assert manifest.get('root_authorized_once') is True
    unit = 'grpo-lab-' + identity.lower() + '.service'
    assert manifest['unit'] == unit and unit in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID')
    info = root.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
    for relative, module in (('imports', 'GRPO_LAB_V2_IMPORT_DIR'), ('capture', 'GRPO_LAB_CAPTURE_DIR'),
        ('resident', 'GRPO_LAB_V2_RESIDENT_DIR')):
        assert os.environ[module] == str(root / relative)
    for source in (Path(__file__).resolve(), lab / 'orchestration/resume_head_updated_acting_actor_parent_v2.py'):
        assert manifest['source_sha256'][str(source.relative_to(lab.parent))] == hashlib.sha256(source.read_bytes()).hexdigest()
    return root


baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
changes = roots = 0
class UpdatedNamespaceActivation(ast.NodeTransformer):
    def visit_Assign(self, node):
        global roots
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'root':
            node.value = ast.parse('_updated_manifest_scope()', mode='eval').body
            roots += 1
        return self.generic_visit(node)
    def visit_Try(self, node):
        global changes
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'hook.ResidentGuardError':
                node.body[index + 1:index + 1] = ast.parse(
                    'from native_current_head_adapter_resident_v1 import install as install_updated_resident\ninstall_updated_resident()\n'
                    'from native_current_head_adapter_capture_v1 import install as install_updated_head\ninstall_updated_head()\n'
                    'from native_current_head_scheduler_finish_v1 import install as install_scheduler_finish\ninstall_scheduler_finish()').body
                changes += 1
                break
        return self.generic_visit(node)
tree = UpdatedNamespaceActivation().visit(tree)
assert changes == roots == 1, 'Exact root-manifest namespace and updated hook order required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
