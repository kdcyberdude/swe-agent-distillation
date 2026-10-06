"""Frozen compactor activation uses its exact root manifest and service cgroup."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import stat


def _frozen_manifest_scope():
    lab = Path(__file__).resolve().parents[2]
    path = Path(os.environ['GRPO_LAB_FROZEN_COMPACTOR_MANIFEST']).resolve()
    manifest = json.loads(path.read_text())
    identity = manifest['id']
    assert re.fullmatch(r'RESUMFROZEN[A-Z0-9]{1,48}', identity)
    root = lab / 'experiments' / identity
    assert path == root / 'manifest.json' and manifest['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1'
    assert manifest.get('root_authorized_once') is True and manifest['frozen_policy'] is True
    assert manifest['current_head_capture_enabled'] is False
    unit = 'grpo-lab-' + identity.lower() + '.service'
    assert manifest['unit'] == unit and unit in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID')
    info = root.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
    for relative, key in (('imports', 'GRPO_LAB_V2_IMPORT_DIR'), ('capture', 'GRPO_LAB_CAPTURE_DIR'), ('resident', 'GRPO_LAB_V2_RESIDENT_DIR')):
        assert os.environ[key] == str(root / relative)
    for source in (Path(__file__).resolve(), lab / 'orchestration/resume_frozen_compactor_actor_parent_v1.py'):
        assert manifest['source_sha256'][str(source.relative_to(lab.parent))] == hashlib.sha256(source.read_bytes()).hexdigest()
    return root


baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
roots = 0
class FrozenNamespaceActivation(ast.NodeTransformer):
    def visit_Assign(self, node):
        global roots
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'root':
            node.value = ast.parse('_frozen_manifest_scope()', mode='eval').body
            roots += 1
        return self.generic_visit(node)
tree = FrozenNamespaceActivation().visit(tree)
assert roots == 1, 'Exact frozen root-manifest namespace required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
