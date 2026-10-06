"""Updated byte witness, same head scorer, then scheduler-only cancellation hook."""
import ast
from pathlib import Path

baseline = Path(__file__).resolve().parents[1] / 'resume_acting_activation_site_v2/sitecustomize.py'
tree = ast.parse(baseline.read_text())
changes = 0
class UpdatedActivation(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and 'RESUMACTING4090V2' in node.value:
            node.value = node.value.replace('RESUMACTING4090V2', 'RESUMHEADUPDATEDACTING5090V1')
        return node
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
tree = UpdatedActivation().visit(tree)
assert changes == 1, 'Exact updated resident/head/finish install order after V5/32k required'
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
