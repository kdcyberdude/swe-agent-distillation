"""Join complete original quality and closed600s evidence without relabeling either."""
import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import time

from prepare_partition import ROOT,HERE,sha,save
from cast_quality_coverage import coverage
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS
from inference_adk_sustained_quality_admission import configuration_signature
from gpu_queue import UUIDS

PEAK_FLOPS=sum(int(Decimal(str(value))*10**12) for value in BF16_FP32_ACCUM_TFLOPS)


def requirements(quality,performance,spec):
    fixed=performance['fixed_window'];windows=performance['minute_windows'];flops=performance['prefill_bounds']['prefill_FLOPs_lower']
    recomputed=100*flops/(600*PEAK_FLOPS)
    checks=dict(original_corpus=quality['original_cases']==1501 and quality['required_original_correct_cases']==1458,
        all_first_responses=quality['first_responses_observed']==quality['independently_qualified_cases']==1501 and quality['remaining_cases']==0,
        all_original_correct_preserved=quality['qualified_original_correct_cases']==1458 and not quality['native_correct_candidate_incorrect'],
        full_quality_status=quality['full_quality_qualified'] is True and quality['full_corpus_complete'] is True,
        exact_same_configuration=quality['configuration_signatures']==[configuration_signature(spec)],
        exact_six_devices=spec['serving_gpu_uuids']==UUIDS,
        closed_successful_performance=performance['closed'] is True and performance['receipt']['exit_code']==0 and performance['completion_observer_qualified'] is True,
        fixed600=fixed['seconds']==600 and fixed['end_monotonic_ns']-fixed['start_monotonic_ns']==600*10**9,
        useful_MFU_above50=type(flops) is int and 2*flops>600*PEAK_FLOPS and performance['prefill_only_MFU_lower_pct']>50
            and math.isfinite(recomputed) and math.isclose(recomputed,performance['prefill_only_MFU_lower_pct'],rel_tol=1e-12),
        ten_complete_minutes=[r['minute'] for r in windows]==list(range(1,11)) and all(r['bounds']['wall_seconds']==60 for r in windows),
        every_minute_above50=len(windows)==10 and all(type(r['bounds']['prefill_FLOPs_lower']) is int and 2*r['bounds']['prefill_FLOPs_lower']>60*PEAK_FLOPS
            and math.isfinite(r['prefill_only_MFU_lower_pct']) and r['prefill_only_MFU_lower_pct']>50
            and math.isclose(100*r['bounds']['prefill_FLOPs_lower']/(60*PEAK_FLOPS),r['prefill_only_MFU_lower_pct'],rel_tol=1e-12) for r in windows),
        all_counter_power_windows=performance['all_fixed_windows_counter_power_coverage_passed'] is True and performance['fixed_window_hardware']['all_six_DRAM_PCIe_coverage_passed'] is True
            and performance['fixed_window_power_energy']['min_power_coverage']>=.995
            and all(r['hardware']['all_six_DRAM_PCIe_coverage_passed'] is True and r['power_energy']['min_power_coverage']>=.995 for r in windows),
        complete_actual_work=performance['model_step_completeness']['verified'] is True and performance['model_step_completeness']['all_scheduled_model_steps_completed'] is True
            and performance['model_step_completeness']['matched_response_ids']==performance['responses']
            and performance['model_step_completeness']['original_uncached_queries']==performance['responses']*31489,
        natural_public_and_repeat_gates=performance['responses']>=12 and len(performance['public_repeat_grades'])==performance['responses'] and all(r['public_grader_passed'] is True for r in performance['public_repeat_grades']),
        whole_cold_model_energy=performance['whole_cold_model_seconds']>600 and performance['whole_cold_model_power_energy']['min_power_coverage']>=.995,
        collectors_closed=performance['collector_closure']['exports_complete'] is True)
    return dict(qualified=all(checks.values()),checks=checks,unmet_requirements=[k for k,v in checks.items() if not v])


def qualify(output):
    quality=coverage();performance_path=HERE/'cast_sustained_diagnostic_closed_audit_v1.json';performance=json.loads(performance_path.read_text())
    spec_path=HERE/'cast_sustained_diagnostic_spec_v1.json';spec=json.loads(spec_path.read_text());assessment=requirements(quality,performance,spec)
    if not assessment['qualified']:
        print(json.dumps(dict(qualified=False,independently_qualified_cases=quality['independently_qualified_cases'],remaining_cases=quality['remaining_cases'],unmet_requirements=assessment['unmet_requirements'])));return
    # Validate archived provenance and the actual terminal receipt before final
    # publication. Earlier provisional/failed evidence remains byte-identical.
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/performance['receipt']['label']
    assert json.loads((job/'receipt.json').read_text())==performance['receipt']
    manifest=json.loads((job/'job.json').read_text());assert sha(spec_path)==manifest['source_sha256'][str(spec_path)]
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    audit_sha=performance['independent_audit_source_sha256'];assert sha(HERE/'audit_sources'/(audit_sha+'.py'))==audit_sha
    leaves={}
    for name,key in [('cast_screen_closed_audit_v3.json','numerical_screen_passed'),('cast_prefix_closed_audit_v1.json','cast_prefix_screen_passed'),
                     ('cast_policy_prefix_closed_audit_v1.json','cast_policy_prefix_screen_passed'),('cast_budget_failure_recovery_v1.json','independent_short_evidence_passed')]:
        path=HERE/name;assert json.loads(path.read_text())[key] is True;leaves[str(path)]=sha(path)
    for receipt in quality['reports']:
        path=Path(receipt['path']);assert sha(path)==receipt['sha256']
        if receipt['completed_segment_qualified']:
            audit=json.loads(path.read_text())
            for digest in audit['source_sha256'].values():assert sha(HERE/'audit_sources'/(digest+'.py'))==digest
    # One final sequential read after all quality runs verifies checkpoint bytes
    # following the workstation's storage recovery; no benchmark or stress I/O.
    official=HERE/'checkpoint_official_integrity_CPU_v1.json';identity=json.loads(official.read_text())
    model=Path(identity['model_file']);before=model.stat();began=time.monotonic();digest=hashlib.sha256();size=0
    with model.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk);size+=len(chunk)
    after=model.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)==(spec['weight_bytes'],spec['weight_mtime_ns'])
    assert digest.hexdigest()==identity['expected_sha256'] and size==identity['expected_bytes']
    assert sha(model.parent/'config.json')==spec['model_config_sha256']
    result=dict(near32k_sustained_and_full_quality_qualified=True,assessment=assessment,
        quality=quality,performance_receipt=str(performance_path),performance_receipt_sha256=sha(performance_path),
        performance_spec_sha256=sha(spec_path),numerical_and_short_proofs=leaves,
        useful_MFU_lower_pct=performance['prefill_only_MFU_lower_pct'],minimum_minute_MFU_lower_pct=min(r['prefill_only_MFU_lower_pct'] for r in performance['minute_windows']),
        server_phase_rates=performance['server_phase_rates'],fixed600_power_energy=performance['fixed_window_power_energy'],fixed600_hardware=performance['fixed_window_hardware'],
        whole_cold_model_seconds=performance['whole_cold_model_seconds'],whole_cold_model_power_energy=performance['whole_cold_model_power_energy'],
        final_read_only_checkpoint_integrity=dict(bytes=size,sha256=digest.hexdigest(),wall_seconds=time.monotonic()-began,official_identity_receipt_sha256=sha(official)),
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())},
        scope='Original natural near32K retrieval performance cohort,31489 useful prompt tokens,32K configured cap, QAT/BF16 and exact six physical cards. '
              'Conservative prompt-only lower FLOP credit excludes decode/head/padding/async extras; all communication/waits included. '
              'All1501 canonical first responses/all1458 originally correct required. Phase rates include natural final reply spanning fixed end. '
              'This is not nativeSWE, full32768 useful occupancy, long-generation MFU, wall-plug energy or universal quality equivalence. '
              'Final primary goal-completion review remains separate; no service or system default is changed.')
    if output:save(output,result)
    print(json.dumps(dict(qualified=True,useful_MFU_lower_pct=result['useful_MFU_lower_pct'],independently_qualified_cases=1501,output=str(output) if output else None)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    qualify(parser.parse_args().output)
