"""Installed torchrun parser-only regression; no launcher or worker execution."""
import contextlib,hashlib,io,json,os,resource,signal,time
from pathlib import Path
H=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
P='grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'
def ref(p):
    b=p.read_bytes();assert len(b)<=2*2**20
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    start=time.monotonic();signal.alarm(120)
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'])
    worker=H/(P+'worker-v3.py');prep_path=H/(P+'preparation-v3.json')
    raw=worker.read_bytes();oldraw=(H/(P+'worker-v2.py')).read_bytes()
    assert raw.replace(b"PREP=Path(str(PREFIX)+'preparation-v3.json')",b"PREP=Path(str(PREFIX)+'preparation-v2.json')")==oldraw
    prep=json.loads(prep_path.read_text());old=json.loads((H/(P+'preparation-v2.json')).read_text())
    expected=dict(old['source_sha256']);expected.pop(str(H/(P+'worker-v2.py')))
    expected[str(worker)]={k:v for k,v in ref(worker).items() if k!='path'}
    assert prep['source_sha256']==expected and len(expected)==66
    assert prep['job_label']=='grpo31_native_TP2_peer_probe_resume_20261011_v3'
    command=list(old['future_command']);command[6]=str(worker);command.insert(6,'--')
    assert prep['future_command']==command and command[6]=='--' and command[7]==str(worker)
    for k in ['limits','cases','native_environment','pair_UUIDs','physical_GPUs','CUDA_enum_source_repair','queue_output_recovery']:
        assert prep[k]==old[k]
    # Explicit root authorization permits this installed CPU import/parser only.
    # Do not call the torchrun executor, CUDA API, or native worker.
    import torch.distributed.run as installed
    diagnostic=io.StringIO()
    with contextlib.redirect_stderr(diagnostic):
        try:installed.get_args_parser().parse_args(old['future_command'][3:])
        except SystemExit as e:assert e.code==2
        else:raise AssertionError('Old --run must reproduce installed-parser ambiguity')
    assert 'ambiguous option: --run' in diagnostic.getvalue()
    parsed=installed.get_args_parser().parse_args(command[3:])
    assert parsed.training_script==str(worker) and parsed.training_script_args==command[8:]
    assert parsed.nnodes=='1' and parsed.nproc_per_node=='2' and parsed.standalone is True
    log=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/grpo31_native_TP2_peer_probe_resume_20261011_v2/log.txt')
    assert log.stat().st_size<=2048 and 'ambiguous option: --run' in log.read_text()
    prior=json.loads((H/(P+'proof-v2.json')).read_text());assert prior['passed'] and prior['all_source_paths_canonical']
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;assert peak<=1024*1024
    result=dict(schema='grpo31_native_TP2_torchrun_argument_source_proof_v3',passed=True,source_review_passed=True,blockers=[],gates=4,negative_controls=1,
        worker=ref(worker),preparation=ref(prep_path),launcher=ref(H/(P+'launch-v1.py')),
        source_registry_paths=66,source_registry_bytes=prep['source_registry_bytes'],
        exact_worker_inverse_only_PREP_filename=True,exact_command_inverse_only_worker_identity_and_separator=True,
        installed_parser=ref(Path(installed.__file__).resolve()),old_parser_error='ambiguous option: --run could match --run-path, --run_path',
        parsed=dict(training_script=parsed.training_script,training_script_args=parsed.training_script_args,nnodes=parsed.nnodes,nproc_per_node=parsed.nproc_per_node,standalone=parsed.standalone),
        actual_failure_log=ref(log),reused_canonical_source_gate_and_prior_controls=ref(H/(P+'proof-v2.json')),
        CPU_framework_import_scope='Installed torch.distributed.run get_args_parser only; no executor or CUDA API called.',
        worker_launcher_GPU_model_DSO_manual_payload_service_queue_lease_actions=0,all_runtime_qualification_held=True,
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-start,peak_RSS_KiB=peak,RSS_cap_KiB=1024*1024))
    out=H/(P+'proof-v3.json');assert not out.exists();out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    signal.alarm(0);print(json.dumps(result))
if __name__=='__main__':main()
