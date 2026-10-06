"""ROOT-only reconcile and revalidate saved attempts 0/2; no generation."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import paired_internal_validation_entry_v2 as original
import paired_internal_validation_exact8_cleanup_v1 as cleanup
import root_close_actual_final_paired_internal_v1 as closure

OUT = LAB / 'experiments/PAIRINTERNALFINALBOOT3A'
RECOVERY = OUT / 'root_recovered_saved_attempts_0_2_v1.json'
FAILURE = LAB / 'reports/ROOT_actual_final_paired_original_failure_closure_execution_v1.json'
FAILURE_SHA = '544ceb67500677e1ac2fcbed45eac0bed426df5a843fd2d9143d17c87757ff02'
c = original.c


def compare_existing(path, value):
    c.require(path.is_file() and c.load(path) == value, 'Published original strict receipt changed')


# Original validator/math/raw gates, with only already-published proof writes
# changed to comparisons. Saved proof bytes are never overwritten.
_tree = ast.parse(inspect.getsource(original.validate_episode))
_mkdir = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'output.mkdir':
        node.keywords.append(ast.keyword(arg='exist_ok', value=ast.Constant(True))); _mkdir += 1
assert _mkdir == 1
_namespace = dict(original.validate_episode.__globals__)
_namespace['parent'] = SimpleNamespace(p=SimpleNamespace(create=compare_existing))
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _namespace)
validate_saved = _namespace['validate_episode']


def recover():
    started = time.monotonic()
    manifest, owner = closure.immutable_inputs()
    c.require(c.sha(FAILURE) == FAILURE_SHA, 'Preserved original failed collector closure required')
    failed = c.load(FAILURE)
    c.require(failed['returncode'] == 0, 'ROOT original failure cleanup execution did not close')
    for name in ('root_actual_natural_terminal_paired_internal_v1.json', 'root_actual_exact_lease_closed_v1.json'):
        c.require((OUT / name).is_file(), 'Original terminal and exact lease closure required')
    terminal = c.load(OUT / 'root_actual_natural_terminal_paired_internal_v1.json')
    ended = c.load(OUT / 'root_actual_exact_lease_closed_v1.json')
    c.require(terminal['original_owner'] == owner and terminal['classification'] == 'runtime_failure'
        and terminal['actual_exitcode'] == 1 and ended['ended_lease']['ended'] is True
        and ended['terminal'] == closure.link(OUT / 'root_actual_natural_terminal_paired_internal_v1.json'),
        'Exact original failed terminal and ended lease required')
    original.parent.parent.verify_pins(manifest['source_sha256'])
    rows = []
    for index in (0, 2):
        row = manifest['episodes'][index]; run = Path(row['output_directory'])
        c.require(run in cleanup.exact_paths() and not (run / 'collection_attempt_result_v1.json').exists(),
            'Only saved cleanup-interrupted attempts 0/2 admitted')
        reconciled = cleanup.AttemptDockerCleanup()(run)
        c.require(reconciled['reconciled'] is True, 'Exact saved-attempt Docker reconciliation required')
        cleanup_path = run / 'root_recovered_Docker_cleanup_v1.json'
        original.parent.p.create(cleanup_path, reconciled)
        local = {**manifest, 'binding': manifest['policy_bindings'][row['arm']],
            'legacy_development_exposure_preserved': row['legacy_development_exposure_preserved']}
        verified = validate_saved(row, run, local)
        raw = c.load(run / 'result.json')
        verified.update(output_directory=str(run), failure_counted=not verified['resolved'],
            Docker_cleanup_verified=True, actual_wall_seconds=raw['elapsed_seconds'],
            recovered_without_generation=True, original_collector_failure={'path': str(FAILURE), 'sha256': FAILURE_SHA},
            recovery_Docker_cleanup={'path': str(cleanup_path), 'sha256': c.sha(cleanup_path)})
        path = run / 'root_recovered_collection_attempt_result_v1.json'
        original.parent.p.create(path, {k: v for k, v in verified.items() if k != 'all_agent_cases'})
        rows.append({'attempt_index': index, 'result': {'path': str(path), 'sha256': c.sha(path)}})
    original.parent.p.create(RECOVERY, {'kind': 'paired_internal_saved_0_2_recovery_v1', 'status': 'pass',
        'original_manifest': {'path': str(cleanup.OLD_MANIFEST), 'sha256': cleanup.OLD_SHA},
        'original_owner': owner, 'original_collector_failure': {'path': str(FAILURE), 'sha256': FAILURE_SHA},
        'original_terminal': closure.link(OUT / 'root_actual_natural_terminal_paired_internal_v1.json'),
        'original_ended_lease': closure.link(OUT / 'root_actual_exact_lease_closed_v1.json'),
        'saved_attempts': rows, 'generation_calls': 0, 'retry_count': 0, 'outcomes_preserved': True,
        'recovery_wall_seconds': time.monotonic() - started,
        'source_sha256': {str(Path(p).relative_to(c.ROOT)): c.sha(Path(p))
            for p in (__file__, cleanup.__file__)}})
    return {'path': str(RECOVERY), 'sha256': c.sha(RECOVERY)}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(recover() if args.execute else {'status': 'CPU_dry_no_actions',
        'recover_exact_saved_attempts': [0, 2], 'generation_calls': 0, 'Docker_actions': 0}))


if __name__ == '__main__': main()
