"""Strict actual K16/Neumaier receipt, source and metric audit."""
import ast
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated_readout as previous
import e2b_attention_bmm_alignment_resume_20261008_compensated16 as worker

JOB = worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_head0_compensated16_resume_20261008_gpu1_v1'
ARMS = ('BF16_chunk16_FP32_Kahan', 'BF16_chunk32_FP32_Neumaier')


def assess(output):
    raw = Path(previous.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'assess')
    code = ast.get_source_segment(raw, node)
    for before, after in (
        ('compensated-admitted-plan-v1.json', 'compensated16-admitted-plan-v1.json'),
        ('compensated-manifest-v1.json', 'compensated16-manifest-v1.json'),
        ('worker.previous.plan_contract(prep, plan)', 'worker.previous.previous.plan_contract(prep, plan)'),
        ("'e2b_attention_bmm_alignment_resume_20261008_compensated.py')}\"",
         "'e2b_attention_bmm_alignment_resume_20261008_compensated.py', 'e2b_attention_bmm_alignment_resume_20261008_compensated16.py')}\""),
        ('len(inventory) == 14 and len(files) == 13', 'len(inventory) == 15 and len(files) == 14'),
        ('e2b_attention_bmm_alignment_compensated_operation_v1', 'e2b_attention_bmm_alignment_compensated16_operation_v1'),
        ('ACTUAL_COMPENSATED_AV_PASS_DQ_ONE_COORDINATE_FAILURE', 'ACTUAL_NEUMAIER_AV_DQ_PASS_K16_STOPPED_SLOWER'),
    ):
        worker.original.require(code.count(before) == 1, 'Frozen compensated audit seam changed: ' + before)
        code = code.replace(before, after, 1)
    namespace = {**vars(previous), 'worker': worker, 'JOB': JOB, 'ARMS': ARMS, '__file__': str(Path(__file__).resolve())}
    exec(compile(code, __file__ + ':same-strict-audit-K16-Neumaier', 'exec'), namespace)
    namespace['assess'](output)


if __name__ == '__main__':
    parser = previous.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    assess(parser.parse_args().output)
