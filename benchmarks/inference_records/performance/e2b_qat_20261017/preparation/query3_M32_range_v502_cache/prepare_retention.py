"""Derive the range archive audit without changing numerical or timing gates."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    helper_path = HERE.parent / 'MTP2_M32_current_v502_cache/prepare.py'
    spec = importlib.util.spec_from_file_location('exact_derivation', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    before = """        ratios = row['original_native_graph_ratios']
        assert not ratios and not row['predeclared_10percent_gate_passed']
        assert numeric['complete_numerical_gate_passed'] and len(numeric['cases'])==2
        qualifies = False
"""
    after = """        ratios = row['original_native_graph_ratios']
        assert numeric['complete_numerical_gate_passed'] and len(numeric['cases'])==34
        assert [case['label'] for case in numeric['cases']] == [
            'current_q3_contexts'+str(count) for count in range(95,129)]
        expected = [case['native_over_candidate_GPU_ratio']['cuda_graph'][state]
            for case in numeric['cases'] for state in ('evicted_256MiB','warm')]
        assert ratios==expected
        qualifies = bool(passed and len(ratios)==68 and min(ratios)>=1.10)
        assert qualifies==row['predeclared_10percent_gate_passed']
        selected = [int(case['label'].removeprefix('current_q3_contexts'))
            for case in numeric['cases']
            if min(case['native_over_candidate_GPU_ratio']['cuda_graph'].values())>=1.10]
        parent = read(HERE.parent/'query3_M32_v502_cache/closed_operations_v502_cache.json')
        control = next(r for r in parent['per_architecture'] if r['architecture']==arch)
        if 128 in selected and 128 not in control['shortlisted_context_counts']:
            selected.remove(128)
        assert row['count128_requires_both_original_and_current_gate']
        assert selected==row['shortlisted_context_counts']
"""
    result = helper.derive(HERE.parent/'query3_M32_mixed_v502_cache/close_operations.py',
        HERE/'close_operations.py', [
            ('inference_adk_qat_query3_mixed_closure.py', 'inference_adk_qat_query3_range_closure.py'),
            ('q3-mixed-readback', 'q3-range-readback'),
            ('runs_query3_M32_mixed_', 'runs_query3_M32_range_'),
            (before, after),
            ("case_count=len(numeric['cases']),source_pins=row['source_pins_verified']",
             "case_count=len(numeric['cases']),source_pins=row['source_pins_verified'],\n"
             "            shortlisted_context_counts=selected"),
            ('artifact hashes and numerical decisions verified; timing is explicitly unmeasured.',
             'artifact hashes and unchanged numerical/per-shape timing decisions verified.'),
        ])
    report = dict(passed=True, derivation=result,
        original_source_and_raw_hash_guards_preserved=True, expected_cases_per_architecture=34,
        unchanged_ratio_threshold=1.10, count128_requires_both_original_and_current_gate=True,
        shortlist_rederived=True, serving_or_quality_qualified=False)
    helper.write(HERE/'operation_retention_derivation.json',report)
    print(json.dumps(dict(passed=True,exact_source_inverse=True,archive_execution_pending=True)))
