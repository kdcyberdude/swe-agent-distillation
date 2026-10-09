"""Same bounded source preparation for the actual one-coordinate follow-up."""
import ast
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated_prepare as previous
import e2b_attention_bmm_alignment_resume_20261008_compensated16 as worker


def prepare():
    text = Path(previous.__file__).read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'prepare')
    code = ast.get_source_segment(text, node)
    patches = [
        ('fp32-readout-result-v1.json', 'compensated-readout-result-v1.json', 1),
        ('ACTUAL_FP32_ARMS_STOPPED_CLEARLY_SLOWER', 'ACTUAL_COMPENSATED_AV_PASS_DQ_ONE_COORDINATE_FAILURE', 1),
        ('e2b_attention_bmm_alignment_resume_20261008_fp32_readout.py',
         'e2b_attention_bmm_alignment_resume_20261008_compensated_readout.py', 1),
        ('fp32-readout-CPU-receipt-v1.json', 'compensated-readout-CPU-receipt-v1.json', 1),
        ('worker.previous.plan_contract', 'worker.previous.previous.plan_contract', 3),
        ('e2b_attention_bmm_compensated_preparation_v1', 'e2b_attention_bmm_compensated16_preparation_v1', 1),
        ('compensated-CPU-source-proof-v1.json', 'compensated16-CPU-source-proof-v1.json', 1),
        ('compensated-admitted-plan-v1.json', 'compensated16-admitted-plan-v1.json', 1),
        ('compensated-manifest-preparation-v1.json', 'compensated16-manifest-preparation-v1.json', 1),
        ('e2b_attention_bmm_alignment_head0_compensated_resume_20261008_gpu1_v1',
         'e2b_attention_bmm_alignment_head0_compensated16_resume_20261008_gpu1_v1', 1),
        ('expected_actual_owned_unique_files=13', 'expected_actual_owned_unique_files=14', 1),
    ]
    for before, after, count in patches:
        worker.original.require(code.count(before) == count, 'Frozen preparation seam changed: ' + before)
        code = code.replace(before, after)
    start = code.index('        decision=')
    stop = code.index('        policy=', start)
    code = code[:start] + "        decision='Can BF16 dot K16 with Kahan, or K32 with Neumaier combination, remove the single remaining actual dQ outlier while preserving the strict AV gates and measured speed margin? Exactly two variants; fresh shared represented F64 references and unchanged tolerances; output allocation and store included; stop slower than1.10x native.',\n" + code[stop:]
    start = code.index('        arithmetic_hypothesis=')
    stop = code.index('        reference_reuse=', start)
    code = code[:start] + "        arithmetic_hypothesis='Both prior K32/K128 arms passed AV but each failed only dQ coordinate(1029,373). K32 error8.89144e-11 exceeded unchanged8.21922e-11 budget. K16 halves the inner-dot reduction; Neumaier handles cancellation when a chunk dominates the running total. A CPU ideally rounded chunk model agrees with the actual represented F64 reference and fits the budget, but does not model tensor-core internal accumulation; it cannot qualify either candidate.',\n" \
        + "        performance_hypothesis='Actual prior compensated K32 AV/dQ medians0.56336/0.55565ms versus native0.69030/0.69190ms leave0.127/0.136ms observed diagnostic margin. K16 doubles chunk combination frequency; K32 Neumaier adds compensation work. Both remain provisional and stop above1.10x native. No hardware-ceiling claim.',\n" + code[stop:]
    before = "    prep.pop('CPU_admission_proof', None)\n"
    after = "    diagnosis = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-one-outlier-CPU-diagnosis-v1.json'\n" \
            "    prep['source_sha256'][str(diagnosis)] = original.sha(diagnosis)\n" + before
    worker.original.require(code.count(before) == 1, 'Prior admission metadata seam changed')
    code = code.replace(before, after, 1)
    namespace = {**vars(previous), 'worker': worker, '__file__': str(Path(__file__).resolve())}
    exec(compile(code, __file__ + ':same-bounded-preparation-actual-single-outlier', 'exec'), namespace)
    namespace['prepare']()


if __name__ == '__main__':
    prepare()
