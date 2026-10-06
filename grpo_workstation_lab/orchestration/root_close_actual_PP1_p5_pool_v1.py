"""ROOT-only exact fifth-policy pool retirement after complete prescribed group6."""
import ast
import hashlib
import json
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / 'reports/root_original_P5_pool_retirement_unexecuted_source_template_v1.json'
TEMPLATE_SHA = '8942920f1b4228236c5862ad17bb7b73041b907daf14421f76c57f081832ac21'
BINDINGS = {'PENDING_ACTUAL_GROUP6_ID': 'FRESHHEADPP1THREEFASTAPI5ITER6',
    'PENDING_ACTUAL_GROUP6_PID': 711554, 'PENDING_ACTUAL_GROUP6_START': 8530121,
    'PENDING_ACTUAL_GROUP6_INVOCATION': '0b598543b3fd4e92b98dc812bcaf85e8'}


def closure_source():
    if hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() != TEMPLATE_SHA:
        raise RuntimeError('Exact immutable source-only retirement template required')
    tree = ast.parse(json.loads(TEMPLATE.read_text())['source']); seen = dict.fromkeys(BINDINGS, 0)
    class Bind(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in BINDINGS:
                seen[node.id] += 1
                return ast.copy_location(ast.Constant(BINDINGS[node.id]), node)
            return node
    tree = ast.fix_missing_locations(Bind().visit(tree))
    if seen != {'PENDING_ACTUAL_GROUP6_ID': 2, 'PENDING_ACTUAL_GROUP6_PID': 1,
            'PENDING_ACTUAL_GROUP6_START': 1, 'PENDING_ACTUAL_GROUP6_INVOCATION': 1}:
        raise RuntimeError('Only exact actual collector placeholders may change')
    return ast.unparse(tree) + '\n'


def main():
    exec(compile(closure_source(), __file__, 'exec'), globals())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--execute', action='store_true')
    if parser.parse_args().execute:
        main()
    else:
        print(json.dumps({'CPU_dry_only': True, 'service_actions': 0, 'five_saved_original_owner_epochs_bound': True,
            'actual_prescribed_group6_completion_required': True, 'campaign_counter_mutations': 0}))
