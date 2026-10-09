"""Held six-rank initialization screen with original lease and resource guards."""
import argparse
import importlib.util
import inspect
from pathlib import Path

import sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1 as original

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-raw-resident-training-resume-20261009-'
spec = importlib.util.spec_from_file_location('held_raw_resident_entry', HERE / (PREFIX + 'entry-v3.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require


def controller_source():
    return worker.routed(inspect.getsource(original.controller), (
        ("job['kind']=='performance' and job['diagnostic_timing'] is False", "job['kind']=='diagnostic' and job['diagnostic_timing'] is True"),
        ("job['timeout_seconds']==2700", "job['timeout_seconds']==1440"),
        ("for mode in ('candidate','control'):", "for mode in ('candidate',):"),
        ('sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py', PREFIX + 'entry-v3.py'),
        ('time.monotonic()-start<=1230 and time.monotonic()-began<=2620', 'time.monotonic()-start<=630 and time.monotonic()-began<=1380'),
        ("all((active/f'packed-retention-rank{i}.json').exists() for i in range(6))\n                    and not (active/'quality.json').exists() and (active/'adapters.full.safetensors').exists()",
         "all((active/f'raw-resident-init-memory-rank{i}.json').exists() and (active/f'raw-resident-route-rank{i}.json').exists() for i in range(6))\n                    and not (active/'quality.json').exists() and not (active/'adapters.full.safetensors').exists()"),
        ('ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION', 'RAW_RESIDENT_SIX_RANK_INIT_ONLY_COMPLETED_PENDING_CPU_MEMORY_SOURCE_QUALIFICATION'),
        ("'order':['candidate','control']", "'order':['candidate']"),
        ("'same_six_update_schedule':True,'FSDP_owner_optimization':False", "'phase':'init_only','actual_training_updates':0,'candidate_raw_owner':True,'training_peak_fit':'unknown','numerical_qualified':False,'performance_qualified':False"),
        ("'limits':'Fresh matched performance-only warm-checkpoint cohort; no heldout evaluation. Old NLL-inclusive children and historical838s are cost/evidence references only. Single pair does not establish seed robustness, minimum quality crossing or cold-storage whole-job time. CPU source/state/pilot-reuse and host-isolation readout required.'",
         "'limits':'Candidate-only original six-rank initialization, full raw residency and cleanup screen. Zero training updates, warmups or quality forwards. Activation, staging, backward workspace and Adam peak remain unknown. No training speed, MFU, numerical or quality promotion.'"),
    ))


def run(output):
    scope = {**vars(original), '__file__': str(Path(__file__).resolve()),
             'PREP': PREP, 'AP': AP, 'admission': worker.admission}
    exec(compile(controller_source(), __file__ + ':original_init_lifetime_guards', 'exec'), scope)
    scope['controller'](output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, 'Exact held raw-resident controller')
    run(args.output)


if __name__ == '__main__':
    main()
