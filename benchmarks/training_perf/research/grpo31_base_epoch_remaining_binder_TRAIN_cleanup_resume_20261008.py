"""Original bounded cleanup for prescribed rich_3882; task-name seam only."""
import argparse
import ast
import copy
import hashlib
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / 'grpo_workstation_lab/adapters/real5_cleanup_v1.py'
SOURCE_SHA = 'c4ade53e691e7a906fd1e77a3df32c9cb08813854e57aacfed9fe510dd88d14a'


def prepared_cleanup():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original scoped Docker cleanup changed')
    tree = ast.parse(SOURCE.read_text()); original = copy.deepcopy(tree); seam = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == r'(?:agent|verify)-\d+-fastapi_14301\Z':
            node.value = r'(?:agent|verify)-\d+-rich_3882\Z'; seam += 1
    if seam != 1:
        raise ValueError('Exactly one task-name ambiguity guard required')
    inverse = copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node, ast.Constant) and node.value == r'(?:agent|verify)-\d+-rich_3882\Z':
            node.value = r'(?:agent|verify)-\d+-fastapi_14301\Z'
    if ast.dump(inverse, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Original cleanup imports/class/methods/limits changed')
    namespace = {'__name__': '_grpo31_TRAIN_rich3882_original_cleanup', '__file__': str(SOURCE)}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE), 'exec'), namespace)
    return namespace['AttemptDockerCleanup']


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","Docker_calls":0,"GPU_calls":0,"outcome_reads":0}')


if __name__ == '__main__': main()
