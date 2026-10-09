"""Same strict CPU receipt/archive audit for actual compensated BF16 results."""
import ast
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_fp32_readout as previous
import e2b_attention_bmm_alignment_resume_20261008_compensated as worker

HERE, ROOT = worker.HERE, worker.ROOT
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_head0_compensated_resume_20261008_gpu1_v1'
ARMS = ('BF16_chunk32_FP32_Kahan', 'BF16_chunk128_FP32_Kahan')


def assess(output):
    raw = Path(previous.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'assess')
    code = ast.get_source_segment(raw, node)
    patches = [
        ('fp32-admitted-plan-v2.json', 'compensated-admitted-plan-v1.json'),
        ('fp32-manifest-v2.json', 'compensated-manifest-v1.json'),
        ('worker.plan_contract(prep, plan)', 'worker.previous.plan_contract(prep, plan)'),
        ('json.loads(json.dumps(worker.prior.POLICY))', 'json.loads(json.dumps(worker.POLICY))'),
        ("'sft31_sdpa_fp64_reference_v1.py', 'sft31_attention_tail_audit_v1.py')}",
         "'sft31_sdpa_fp64_reference_v1.py', 'sft31_attention_tail_audit_v1.py',\n"
         "        'e2b_attention_bmm_alignment_resume_20261008_compensated.py')}"),
        ("len(inventory) == 13 and len(files) == 12", "len(inventory) == 14 and len(files) == 13"),
        ("runtime['schema'] == 'e2b_attention_bmm_alignment_FP32_operation_v1'",
         "runtime['schema'] == 'e2b_attention_bmm_alignment_compensated_operation_v1'\n"
         "            and runtime['compensated_launch_configuration'] == worker.CONFIG"),
        ("schema='e2b_attention_bmm_alignment_actual_FP32_readout_v1', status='ACTUAL_FP32_ARMS_STOPPED_CLEARLY_SLOWER'",
         "schema='e2b_attention_bmm_alignment_actual_compensated_readout_v1', status='ACTUAL_COMPENSATED_AV_PASS_DQ_ONE_COORDINATE_FAILURE'"),
        ("candidate_accuracy_not_evaluated_due_to_speed=True, numerical_qualification=False, controlled_performance=False,",
         "candidate_accuracy_not_evaluated_due_to_speed=any(\n"
         "            s['status'] == 'STOPPED_CLEARLY_SLOWER' for row in summaries for s in row['screen'].values()),\n"
         "        numerical_qualification=False, controlled_performance=False,\n"
         "        arithmetic_case_gates={row['name']: {arm: row['numerical'][arm]['coordinate_and_each_row_gates_pass']\n"
         "            for arm in ARMS if arm in row['numerical']} for row in summaries},"),
    ]
    for before, after in patches:
        worker.original.require(code.count(before) == 1, 'Frozen typed audit seam changed: ' + before)
        code = code.replace(before, after, 1)
    namespace = {**vars(previous), 'worker': worker, 'original': worker.original,
                 'HERE': HERE, 'ROOT': ROOT, 'JOB': JOB, 'ARMS': ARMS}
    exec(compile(code, __file__ + ':original-strict-audit-compensated-results', 'exec'), namespace)
    namespace['assess'](output)


if __name__ == '__main__':
    parser = previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    assess(parser.parse_args().output)
