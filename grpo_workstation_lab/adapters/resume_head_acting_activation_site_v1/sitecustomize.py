"""Add the sealed current head hook after the working V5/32k activation."""
import ast
from pathlib import Path

baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
changes = 0
class HeadActivation(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and 'RESUMACTING4090V2' in node.value:
            node.value = node.value.replace('RESUMACTING4090V2', 'RESUMHEADACTING5090V1')
        return node
    def visit_Try(self, node):
        global changes
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'hook.ResidentGuardError':
                node.body[index + 1:index + 1] = ast.parse(
                    'from native_current_head_capture_v1 import install as install_current_head\ninstall_current_head()').body
                changes += 1
                break
        return self.generic_visit(node)
tree = HeadActivation().visit(tree)
assert changes == 1, 'Exact current head insertion after V5/32k resident binding required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
