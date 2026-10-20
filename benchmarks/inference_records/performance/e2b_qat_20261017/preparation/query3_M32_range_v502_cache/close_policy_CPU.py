"""Close the actual q3 worker import/forwarding witness without GPU claims."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    recipe = read(HERE/'policy_CPU_job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    receipt, report = read(job/'receipt.json'),read(job/'worker/report.json')
    assert read(job/'job.json') == recipe
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation')
    assert read(job/'launch.json')['source_sha256']==recipe['source_sha256']
    for path,digest in recipe['source_sha256'].items():
        assert sha(path)==digest and sha(job/'sources'/digest)==digest
    assert report['passed'] and report['actual_installer_imports_and_source_guards_passed']
    assert report['combined_local_policy_installed'] and report['policy_toggle_preserves_MTP_hooks']
    assert report['native_forwarding_bodies_mocked'] and not report['CUDA_initialized']
    assert report['GPU_calls']==0
    runtime = report['fixture_runtime']
    assert runtime['drafts']==2 and runtime['shared_embeddings']
    assert runtime['target_dtype']==runtime['draft_dtype']=='torch.bfloat16'
    assert runtime['successful_native_calls']==dict(propose=1,verify=1)
    assert len(runtime['kv_sharing_targets'])==4
    policy = report['query3_fixture_policy']
    assert policy['installed'] and policy['enabled'] and policy['prefill_enabled']
    assert not policy['effective_enabled'] and not policy['selected_calls']
    assert policy['qualified_context_counts']==[] and policy['capability']==[0,0]
    assert policy['helper_sha256']==sha(ROOT/'benchmarks/training_perf/inference_adk_qat_query3_tile.py')
    assert policy['selection_sha256']==sha(HERE/'shortlist_v502_cache.json')
    assert policy['policy_source_sha256']==sha(ROOT/'benchmarks/training_perf/inference_adk_qat_query3_policy.py')
    assert policy['worker_source_sha256']==sha(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_query3_worker.py')
    spec = importlib.util.spec_from_file_location('archive_CPU',HERE.parent/'retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    retained = archive.retain(recipe['label'],'runs_MTP2_q3_policy_import_CPU_v502_cache')
    result = dict(passed=True,source_pins_verified=len(recipe['source_sha256']),
        original_receipt=receipt,CPU_archive=retained,actual_report=report,
        CUDA_initialized=False,native_bodies_mocked=True,
        model_witness_passed=False,serving_trial_admitted=False,task_quality_qualified=False,
        source_sha256=sha(Path(__file__)),
        scope='Actual pinned-image installer/source checks and composed-class native forwarding/toggles. '
              'Native proposal/verifier arithmetic and device properties use CPU fixtures. '
              'No model, GPU branch execution, emitted-ID/stop, task quality, graph or MFU qualification.')
    with (HERE/'policy_import_closed.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,source_pins_verified=result['source_pins_verified'],CPU_archive=retained)))
