"""Record the user's prospective score criterion and its bounded CPU checks."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[5]
HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    target=HERE/'quality_benchmark_nonregression_v631';target.mkdir()
    original=HERE/'paired_accuracy_v36/research_protocol.json'
    proposal=HERE/'quality_gate_ceiling_v630/acceptance_options.json'
    module=ROOT/'benchmarks/training_perf/inference_adk_qat_quality_benchmark_gate.py'
    tests=module.with_name('test_'+module.name)
    protocol=dict(protocol='frozen_benchmark_nonregression_v2',recorded_utc=datetime.now(timezone.utc).isoformat(),
        authority='Explicit user reply in this task',
        question='For final quality qualification, should I require no lower scores on each frozen benchmark '
                 'plus the existing numerical checks, while reporting statistical uncertainty; or retain the '
                 'population-confidence criterion, which cannot pass the fixed 18/18 retrieval cohort?',
        user_answer='No lower benchmark scores; report uncertainty (Recommended)',
        selected_option='A',prior_proposal_sha256=sha(proposal),prior_protocol_sha256=sha(original),
        original_counts=dict(gsm8k=1319,humaneval=164,retrieval=18),
        original_reference_correct=dict(gsm8k=1088,humaneval=115,retrieval=18),
        acceptance=['Candidate correct count must be at least the original reference on every frozen benchmark',
                    'All unique paired items must be complete with Boolean grades',
                    'Existing numerical/finite/semantic checks remain mandatory'],
        positive_loss_margin=0,population_zero_loss_claim=False,historical_verdicts_unchanged=True,
        inference_policy=json.loads(original.read_text())['inference_policy'],
        deployment_APC_required=True,
        future_final_plan='Predeclare bounded matched A/A and A/B runs for the selected candidate before '
            'inference. Preserve prompt/checkpoint/physical routing/caps/grader hashes and report every run. '
            'Keep original reference scores; fresh A/A runs diagnose serving variability and cannot replace '
            'the original reference with a lower score. Repeated outcomes are not new independent items. '
            'No retry until pass, selective regrading or positive loss allowance.',
        uncertainty='Retain original pointwise95% and Bonferroni simultaneous paired score intervals, '
            'exact McNemar diagnostics and population-confidence verdict, separately from finite scores. '
            'Describe serving run variability separately. Finite nonregression does not establish zero '
            'population loss or ADK task accuracy.',
        integration='New assess function must be selected explicitly in a prospective campaign and its '
            'independent closure. Existing quality workers and historical paired_accuracy_v1 stay unchanged.',
        source_sha256={str(path):sha(path) for path in (Path(__file__),module,tests,original,proposal)})
    (target/'user_decision.json').write_text(json.dumps(protocol,indent=2)+'\n')
    command=[sys.executable,'-B','-m','unittest','-v','test_inference_adk_qat_quality_benchmark_gate']
    env=dict(os.environ,PYTHONPATH=str(ROOT/'benchmarks/training_perf'),CUDA_VISIBLE_DEVICES='',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    result=subprocess.run(command,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,timeout=45)
    (target/'CPU_tests.txt').write_text(result.stdout)
    (target/'CPU_controls.json').write_text(json.dumps(dict(passed=result.returncode==0,
        command=command,exit_code=result.returncode,source_sha256=protocol['source_sha256'],
        original_statistics_source_sha256=sha(module.with_name('inference_adk_qat_quality_stats.py')),
        decision_sha256=sha(target/'user_decision.json'),CPU_threads=1,GPU_devices_requested=False),indent=2)+'\n')
    print(result.stdout);assert result.returncode==0
