"""Bounded actual JSON review plus focused scalar corruption controls; no arrays."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
P='e2b-grpo-B1-base-gemv-fusion-actor-actual-readout-resume-20261011-'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45}
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30)); signal.alarm(120); began=time.monotonic()
    cost=HERE/(P+'cost-v1.json'); assert cost.stat().st_mode&0o222==0
    path=HERE/(P+'reader-v1.py'); spec=importlib.util.spec_from_file_location('_actual_B1_JSON_reader',path)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    output=HERE/(P+'proof-v1.json'); assert not output.exists() and not reader.OUT.exists()
    default=subprocess.run([sys.executable,str(path)],capture_output=True,text=True,timeout=10,check=True)
    assert json.loads(default.stdout)=={'default_off':True,'actual_reads':0} and not reader.OUT.exists()
    reads=reader.Reads(); result=reader.run(reads)
    numerical=reader.rpc(reads.values[str(reader.JOB/'worker/candidate/original.sampler.json')])['fusion_actual_operand_numerical']
    assert reader.validate_reports(numerical)==result['numerical_summary']
    rejected=[]
    def bad(name,change):
        value=copy.deepcopy(numerical);change(value)
        try:reader.validate_reports(value)
        except (ValueError,KeyError,TypeError,IndexError):rejected.append(name)
        else:raise AssertionError(name)
    bad('producer_pass_false',lambda n:n.update(passed=False))
    bad('TF32_reference',lambda n:n.update(FP32_reference_TF32=True))
    bad('posthoc_bound',lambda n:n.update(bound_declared_before_arrays=False))
    bad('performance_promotion',lambda n:n.update(actor_performance_qualified=True))
    bad('missing_projection',lambda n:n['reports'].pop())
    bad('duplicate_projection',lambda n:n['reports'][-1].update(projection=n['reports'][0]['projection']))
    bad('wrong_case',lambda n:n['reports'][0].update(case='full_qkv'))
    bad('capture_dummy_ordinal',lambda n:n['reports'][0].update(GPU_replay_ordinal_delta=0))
    bad('missing_operand_copy',lambda n:n['reports'][0].update(represented_operands_copied_inside_actual_graph=False))
    for arm in ('native','candidate'):
        bad(arm+'_outlier',lambda n,a=arm:n['reports'][0]['errors'][a].update(outliers=1))
        bad(arm+'_ratio_above_bound',lambda n,a=arm:n['reports'][0]['errors'][a].update(max_bound_ratio=1.001))
        bad(arm+'_nonfinite',lambda n,a=arm:n['reports'][0]['errors'][a].update(max_abs=float('nan')))
        bad(arm+'_unordered_quantile',lambda n,a=arm:n['reports'][0]['errors'][a].update(bound_ratio_p50_p95_p99=[.9,.1,.2]))
    # Only early actual run guards replay against the same cached serialized records.
    originals=reads.values
    for name,record,change in [
        ('failed_C0',str(reader.JOB/'receipt.json'),lambda r:r.update(exit_code=1)),
        ('wrong_capture_phase',str(reader.JOB/'worker/executed-pair-plan.json'),lambda r:r.update(fusion_phase='unprofiled_pair')),
        ('source_registry_superset',str(reader.JOB/'worker/executed-pair-plan.json'),lambda r:r['source_sha256'].update(unearned='0'*64)),
        ('wrong_original_identity',str(reader.H/(reader.AUTHOR+'preparation-v1.json')),lambda r:r['original_contract']['identity'].update(adapter_sha256='0'*64)),
    ]:
        reads.values=originals.copy();reads.values[record]=copy.deepcopy(originals[record]);change(reads.values[record])
        try:reader.run(reads)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    reads.values=originals
    result['resources']=dict(CPU=45,wall_seconds=time.monotonic()-began,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             retained_metadata_source_bytes=reads.bytes,actual_arrays_recomputed_on_CPU=False)
    result['reader_source']={'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    result['cost']={'path':str(cost),'bytes':cost.stat().st_size,'sha256':hashlib.sha256(cost.read_bytes()).hexdigest()}
    with reader.OUT.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    report=dict(schema='e2b_B1_actual_operand_JSON_review_proof_v1',passed=True,gates=[
        'physical_defaultoff_zero_reads','actual_successful_C0_and_two_graph1_arms','exact154_plus_PREP_source_registry',
        'original_model_adapter_boot_authority','actual_native_graph_RNG_q_terminal_restoration_validators',
        'current_B_registered_binding_and_owned_cleanup','all75_postrequest_represented_operand_scalar_bounds',
        'future_original_unprofiled_pair_prerequisite_only'],negative_controls=rejected,blockers=[],
        prerequisite={'path':str(reader.OUT),'bytes':reader.OUT.stat().st_size,'sha256':hashlib.sha256(reader.OUT.read_bytes()).hexdigest()},
        resources=result['resources'],tensor_model_header_DSO_trace_archive_framework_GPU_calls=0,
        performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False)
    with output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    signal.alarm(0);print(json.dumps(dict(passed=True,gates=len(report['gates']),negative_controls=len(rejected),prerequisite=report['prerequisite'],resources=result['resources'])))


if __name__=='__main__':main()
