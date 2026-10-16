"""Original HF-SDPA held-out scoring of matched17 BMM checkpoints."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
OLD = Path('/alex/gemma_swe_artifacts/small_sft15_20261013')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(7, 11), required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--candidate-job', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    control_label = ('small-sft15-cache16-control17-20261013-v3' if args.seed == 7
                     else 'small-sft15-seed11-control17-20261013-v1')
    for label in (control_label, args.candidate_job):
        receipt = json.loads((JOBS / label / 'receipt.json').read_text())
        if receipt['exit_code'] != 0 or receipt['timed_out']:
            raise ValueError('Closed successful matched training endpoints required')
    control = OLD / control_label / 'rank2.training-state.safetensors'
    path = HERE / 'sft_mfu_20261013/quality_score.py'
    spec = importlib.util.spec_from_file_location('sft30_common_native_quality', path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    run = scorer.run
    if args.seed == 11:
        report = json.loads((OLD / control_label / 'result.json').read_text())
        hashes = {row['initial_adapter_sha256'] for row in report['per_rank']}
        if len(hashes) != 1:
            raise ValueError('One seed11 initial adapter identity required')
        scorer.INITIAL_ADAPTER_SHA = next(iter(hashes))
        code = run.__code__
        if sum(type(value) is int and value == 7 for value in code.co_consts) != 1:
            raise ValueError('Exactly one original scorer initialization seed')
        constants = tuple(11 if type(value) is int and value == 7 else value for value in code.co_consts)
        run = FunctionType(code.replace(co_consts=constants), scorer.__dict__, 'run_seed11')
    run(['control=' + str(control), 'candidate=' + str(args.candidate)], args.output)


if __name__ == '__main__':
    main()
