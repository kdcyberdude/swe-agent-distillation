"""Default-off exclusive current-arithmetic integration6 / sustained600 controller."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-ten-minute-sustained-resume-20261010-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


worker = load(HERE / (PREFIX + 'worker-v2.py'), 'new_continuous_current_MLP_worker')
prior = load(HERE / 'sft31-current-sharded-MLP-replay-resume-20261010-controller-v1.py',
             'frozen_successful_MLP_controller_source')


def controller_source(plan):
    source = prior.controller_source()
    count_before = '''            require(all(row["completed_update1_export"] and row["all_owned_class_and_flags_restored"]
                and not row["cleanup_errors"] and len(row["strict_scopes"]) == 1
                and row["strict_scopes"][0]["strict_region_counts"] == {"warmup": 120, "productive": 120}
                and row["strict_scopes"][0]["complete_backward_calls"] == 120
                and row["strict_scopes"][0]["False5_complete_backward_returns"] == 120
                and row["strict_scopes"][0]["regions_restored_before_accumulation"] == 240
                and row["strict_scopes"][0]["registry_restored"]
                and row["strict_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix update1 GPU-accum private scope counts, False5 and registry restoration")'''
    count_after = '''            actual_updates = scope_rows[0]["training_updates_expected"]
            expected_counts = sustained_counts(actual_updates)
            require(all(row["completed_update1_export"] and row["all_owned_class_and_flags_restored"]
                and row["training_updates_expected"] == actual_updates
                and not row["cleanup_errors"] and len(row["strict_scopes"]) == 1
                and row["strict_scopes"][0]["strict_region_counts"] == expected_counts["strict_regions"]
                and row["strict_scopes"][0]["complete_backward_calls"] == expected_counts["attention_backward_calls"]
                and row["strict_scopes"][0]["False5_complete_backward_returns"] == expected_counts["False5_backward_returns"]
                and row["strict_scopes"][0]["regions_restored_before_accumulation"] == expected_counts["regions_restored_before_accumulation"]
                and row["strict_scopes"][0]["registry_restored"]
                and row["strict_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix sustained N strict counts, False5 and registry restoration")'''
    changes = [
        ('sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py', PREFIX + 'worker-v2.py'),
        ('job[\'timeout_seconds\']==300', "job['timeout_seconds']==plan['budget']['queue_seconds']"),
        ('time.monotonic()-start<=270 and time.monotonic()-began<=285',
         "time.monotonic()-start<=plan['budget']['child_seconds'] and time.monotonic()-began<=plan['budget']['controller_seconds']"),
        (count_before, count_after),
        ('INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD', 'CONTINUOUS_CURRENT_MLP_COHORT_COMPLETED_ALL_QUALIFICATION_HELD'),
        ("'original_first_productive_update':True,'productive_Adam_updates':1", "'original_first_productive_update':False,'productive_Adam_updates':actual_updates"),
    ]
    current = worker.seams.change(source, tuple(changes))
    # Keep legacy artifact fields for retained readers, with truthful cohort scope.
    before = "'limits':'One raw replica32 GPU-accum candidate retains410 raw owners and grouped reuse. Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1 and outer/qv/norm checkpoint replay are preserved; only the inner MLP checkpoint is bypassed. StrictFalse5 restores before ordered GPU adds and tested GPU final casts. Six-way raw byte shards plus one synchronous layer, GPU activations and CPU24/math4 form a new correctness/fit cohort. No observers or native rerun. All retained absolute accuracy holds remain; update1 state diagnostics cannot promote numerical, pilot, complete-training performance, sustained use or hardware limits.'"
    after = "'limits':'Current MLP/P2P/GPU-resident arithmetic, original warmup/reset then genuine Adam1..N and original batches cycling0..5. Full continuous boundary includes validation, stalls and int64 stop broadcasts. Short integration6 is not600s qualification; all numerical/quality/MFU/hardware promotion held. Original raw/outer/qv/norm/strict/registry/lifetime guards retained; legacy receipt names are compatibility fields.'"
    return worker.seams.change(current, ((before, after),))


def run(output, plan_path):
    plan = worker.admission(plan_path)
    scope = {**vars(prior.prior.prior.prior.prior.grouped.original),
             '__file__': str(Path(__file__).resolve()), 'PREP': worker.PREP, 'AP': worker.AP,
             'admission': worker.admission, 'sustained_counts': worker.cohort_source.expected_counts}
    exec(compile(controller_source(plan), __file__ + ':continuous_current_MLP_controller', 'exec'), scope)
    scope['controller'](output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        worker.require(args.plan in worker.APS.values() and args.output, 'Exact new admitted controller')
        plan = worker.admission(args.plan)
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole admitted bounded cohort controller')))
        signal.alarm(plan['budget']['controller_seconds'])
        try: run(args.output, args.plan)
        finally: signal.alarm(0)
