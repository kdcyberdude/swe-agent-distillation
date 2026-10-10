"""Default-off forward-only dynamic sustained reader; root owns every actual admission."""
import ast
import builtins
import hashlib
from pathlib import Path
import sys
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
WORKER_PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
MOUNT_PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
BASE = H / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-actual-reader-v3.py'
BASE_SHA = '1085e05497f1a2fa6bc9e89b0e7cd39580fef8348ef0d67365e3170630ea3759'
WORKER_SHA = 'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645'
CONTROLLER_SHA = '4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05'
PREP_SHA = '5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4'
MOUNT_PREP_SHA = '087fcf95dc697837e5cc4797ee03ee34cabcb65a7e0a9e5223b5a7717f16d5ee'
JOB_LABEL = 'sft31_current_P2P_fused_pack_sustained_ready_fix_resume_20261010_v4'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def change(source, seams):
    result = source
    for before, after in seams:
        require(result.count(before) == 1, 'One exact dynamic sustained seam: ' + before[:80])
        result = result.replace(before, after, 1)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'One exact dynamic sustained inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Whole frozen original-six reader inverse outside dynamic seams')
    ast.parse(result)
    return result


def dynamic_source(source):
    seams = [
        ("JOB_LABEL = 'sft31_current_P2P_fused_pack_integration_mount_fix_resume_20261010_v2'", "JOB_LABEL = '" + JOB_LABEL + "'"),
        ("    require(N == 6 and attention['rank']", "    require(type(N) is int and 1 <= N <= 512 and attention['rank']"),
        ("plan['sustained_runtime']['mode'] == 'integration'", "plan['sustained_runtime']['mode'] == 'sustained'"),
        ("and admission['source_files'] == len(plan['source_sha256']) and admission['actual_productive_updates_required'] == 6,",
         "and admission['source_files'] == len(plan['source_sha256']) and admission['mode'] == 'sustained'\n        and admission['actual_productive_updates_required'] is None\n        and admission['actual_productive_updates_max'] == 512 and admission['productive_seconds_required_min'] == 600,"),
        ("PREFIX + 'root-admit-v3.py'", "PREFIX + 'root-admit-sustained-v4.py'"),
        ("    prefetch = definition(pinned_source(Path(helpers.__file__).name), 'prefetch_stats')",
         "    prefetch = definition(pinned_source(Path(helpers.__file__).name), 'prefetch_stats')\n    prefetch = helpers.replace(prefetch, [('def prefetch_stats(raw, original_layer):', 'def prefetch_stats(raw, original_layer, N):')])"),
        ("'record[\"Work_wait_returned\"] == 413'", "'record[\"Work_wait_returned\"] == 59 * (N + 1)'"),
        ("'record[\"represented_byte_checks_returned\"] == 827'", "'record[\"represented_byte_checks_returned\"] == 119 + 118 * N'"),
        ("'stats[\"raw_gathers_returned\"] == 827'", "'stats[\"raw_gathers_returned\"] == 119 + 118 * N'"),
        ("'len(ledger) == 827 and [r[\"ordinal\"] for r in ledger] == list(range(827))'",
         "'len(ledger) == 119 + 118 * N and [r[\"ordinal\"] for r in ledger] == list(range(119 + 118 * N))'"),
        ('for repetition in range(7):', 'for repetition in range(N + 1):'),
        ("'sum(r[\"async\"] for r in ledger) == 413'", "'sum(r[\"async\"] for r in ledger) == 59 * (N + 1)'"),
        ("'\"async_gathers\":413,\"synchronous_gathers\":414,\"represented_byte_scalar_checks\":827'",
         "'\"async_gathers\":59*(N+1),\"synchronous_gathers\":60+59*N,\"represented_byte_scalar_checks\":119+118*N'"),
        ("prefetch_namespace['prefetch_stats'](raw, lambda row: layer(row, N))",
         "prefetch_namespace['prefetch_stats'](raw, lambda row: layer(row, N), N)"),
        ("'step = functions[\"validate_state\"]'",
         "'step = replace(functions[\"validate_state\"], [(\\'actual[\"scalar\"] == 6\\', \\'actual[\"scalar\"] == _actual_updates\\')])'"),
        ("('actual_productive_updates=1,', 'actual_productive_updates=6,')",
         "('actual_productive_updates=1,', 'actual_productive_updates=_actual_updates,')"),
        ("('all1320_Adam_step_scalars_exactly1=True', 'all1320_Adam_step_scalars_exactly6=True')",
         "('all1320_Adam_step_scalars_exactly1=True', 'all1320_Adam_step_scalars_exactly_actualN=True,expected_Adam_step=_actual_updates')"),
        ("    helpers.ACTIVE, helpers.JOB_LABEL = ACTIVE, JOB_LABEL",
         "    finite = helpers.replace(finite, [('    namespace = dict(vars(provider))', '    namespace = dict(vars(provider))\\n    namespace[\"_actual_updates\"] = _actual_updates')])\n    helpers.ACTIVE, helpers.JOB_LABEL = ACTIVE, JOB_LABEL"),
        ("    require(all(row['actual_updates'] == 6 and row['layer']['slot_epochs_at_close'] == [617, 210] for row in result['per_rank']),\n        'All six continuous slot epochs and terminal update6')",
         "    N = result['actual_productive_updates']\n    require(type(N) is int and 1 <= N <= 512 and result['mode'] == 'sustained'\n        and 600 <= result['measured_loop']['seconds'] <= plan['sustained_runtime']['productive_seconds_max']\n        and all(row['actual_updates'] == N and row['layer']['slot_epochs_at_close'] == [89 + 88 * N, 30 * (N + 1)] for row in result['per_rank']),\n        'Actual bounded N, common productive >=600s, dynamic ordered slot epochs all six')"),
        ("    finite = helpers.finite_pass(meta, runtime_pin, result['qualification'])",
         "    N = result['actual_productive_updates']\n    helpers._actual_updates = N\n    finite = helpers.finite_pass(meta, runtime_pin, result['qualification'])"),
        ("finite['actual_productive_updates'] == 6 and finite['all1320_Adam_step_scalars_exactly6']",
         "finite['actual_productive_updates'] == N and finite['expected_Adam_step'] == N and finite['all1320_Adam_step_scalars_exactly_actualN']"),
        ('full_tensor_report_exported=False, actual_productive_updates=6,',
         'full_tensor_report_exported=False, actual_productive_updates=N, expected_Adam_step=N,'),
        ('single_full_payload_pass=True, all1320_Adam_step_scalars_exactly6=True,',
         'single_full_payload_pass=True, all1320_Adam_step_scalars_exactly_actualN=True,'),
        ('runtime_passed=True, finite_passed=True, actual_productive_updates=6,',
         'runtime_passed=True, finite_passed=True, actual_productive_updates=N,'),
        ('combined_original_six_batch_Adam6_runtime_source_closure_v1', 'combined_sustained_actualN_runtime_source_closure_v1'),
        ('combined_original_six_batch_Adam6_single_pass_tensor_integrity_v1', 'combined_sustained_actualN_single_pass_tensor_integrity_v1'),
        ('combined_Adam6_finite_return_tiny_gate_v1', 'combined_sustained_AdamN_finite_return_tiny_gate_v1'),
    ]
    for line in source.splitlines():
        if 'worker-v3.py' in line or 'controller-v3.py' in line:
            after = line.replace('worker-v3.py', 'worker-v4.py').replace('controller-v3.py', 'controller-v4.py')
            # TP's frozen source still names its V3 worker: preserve the before seam.
            if line.lstrip().startswith('(\"str(H/(P+'):
                after = after.replace('worker-v4.py', 'worker-v3.py', 1)
            seams.append((line, after))
    for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE'):
        line = next(line for line in source.splitlines() if line.startswith(name + ' = H / (PREFIX +'))
        seams.append((line, line.replace('(PREFIX +', '(_readout_prefix +').replace('-v3.json', '-v1.json')))
    require("prepare-{mode}-v3.json" in source, 'Inherited preparation selector')
    seams.append(('prepare-{mode}-v3.json', 'prepare-{mode}-v4.json'))
    # The provider generated this label from the original-six wrapper's reviewed seam.
    old_job = next(line for line in source.splitlines() if line.startswith('JOB_LABEL = '))
    seams[0] = (old_job, "JOB_LABEL = '" + JOB_LABEL + "'")
    prefix_line = next(line for line in source.splitlines() if line.startswith('PREFIX = '))
    seams.append((prefix_line, prefix_line + "\n_readout_prefix = '" + PREFIX + "'"))
    return change(source, seams)


def frozen_provider():
    raw = BASE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASE_SHA, 'Frozen unexecuted original-six V3 reader')
    provider = ModuleType('private_unexecuted_original6_sustained_provider')
    provider.__file__ = str(BASE)
    exec(compile(raw, str(BASE), 'exec'), vars(provider))
    return provider, raw


def load():
    require(all(len(value) == 64 for value in (WORKER_SHA, CONTROLLER_SHA, PREP_SHA)),
            'Default-off preparation waits for frozen repaired source pins')
    provider, raw = frozen_provider()
    provider.PREFIX, provider.WORKER_SHA, provider.CONTROLLER_SHA = WORKER_PREFIX, WORKER_SHA, CONTROLLER_SHA

    def prepared_workload(meta):
        previous = meta.read(H / (MOUNT_PREFIX + 'prepare-sustained-v2.json'), {'sha256': MOUNT_PREP_SHA})
        current = meta.read(H / (WORKER_PREFIX + 'prepare-sustained-v4.json'), {'sha256': PREP_SHA})
        metadata_changes = {'future_queue_schema', 'held_commands', 'job_label', 'prepared_utc',
            'root_binding', 'schema', 'source_check', 'source_preparation_verification', 'source_sha256'}
        require(set(current) == set(previous) and all(current[key] == value for key, value in previous.items()
                    if key not in metadata_changes), 'No new protected fields; exact sustained math/corpus/objective/mount')
    provider._scope_prepared_workload = prepared_workload
    saved = []

    def compile_source(source, filename, *args, **kwargs):
        if filename.endswith(':frozen_original6_reader_inverse'):
            source = dynamic_source(source)
            saved.append(source)
        return builtins.compile(source, filename, *args, **kwargs)
    provider.compile = compile_source
    # Only this newly loaded private module's globals are changed.
    provider.__file__ = str(Path(__file__).resolve())
    reader = provider.load()
    require(len(saved) == 1, 'One actual frozen reader construction source')
    reader._provider_bytes += len(raw)
    reader._readout_prefix = PREFIX
    reader._composed_source = saved[0]
    reader._checkpoint_mount = provider.checkpoint_mount
    reader._prepared_workload = prepared_workload
    return reader


def main():
    if '--run' not in sys.argv:
        print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}')
        return
    # Reuse the compact failure/tiny-gate preservation wrapper from frozen V3.
    provider, _ = frozen_provider()
    tree = ast.parse(provider._scope_source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    source = ast.get_source_segment(provider._scope_source, node)
    source = change(source, (
        ('actual-finite-gate-v3.json', 'actual-finite-gate-v1.json'),
        ('scope_fixed_original6_reader_failure_v3', 'sustained_actualN_reader_failure_v1'),))
    namespace = {**vars(provider), '__file__': str(Path(__file__).resolve()), 'PREFIX': PREFIX,
                 'FAILURE': H / (PREFIX + 'actual-reader-failure-v1.json'), 'load': load}
    exec(compile(source, __file__ + ':whole_frozen_failure_wrapper_inverse', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
