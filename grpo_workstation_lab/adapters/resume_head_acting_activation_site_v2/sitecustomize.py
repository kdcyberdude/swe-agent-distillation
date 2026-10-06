"""Add the narrow scheduler finish observer after unchanged V5/32k/head hooks."""
import ast
from pathlib import Path

baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
changes = 0
class FinishActivation(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and 'RESUMACTING4090V2' in node.value:
            node.value = node.value.replace('RESUMACTING4090V2', 'RESUMHEADACTING5090V2')
        return node
    def visit_Try(self, node):
        global changes
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'hook.ResidentGuardError':
                node.body[index + 1:index + 1] = ast.parse(
                    'from native_current_head_capture_v1 import install as install_current_head\ninstall_current_head()\n'
                    'from native_current_head_scheduler_finish_v1 import install as install_scheduler_finish\ninstall_scheduler_finish()').body
                changes += 1
                break
        return self.generic_visit(node)
tree = FinishActivation().visit(tree)
assert changes == 1, 'Exact scheduler finish insertion after V5/32k/head required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
