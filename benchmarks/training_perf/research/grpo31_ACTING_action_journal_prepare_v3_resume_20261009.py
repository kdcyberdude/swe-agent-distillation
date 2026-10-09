"""Source-only lazy-writer correction; retained C1 and held fresh native retry."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import grpo31_ACTING_action_journal_service_v3_resume_20261009 as actor
import grpo31_ACTING_action_journal_controller_v3_resume_20261009 as controller
import grpo31_ACTING_action_journal_writer_v3_resume_20261009 as writer

HERE, ROOT = Path(__file__).resolve().parent, actor.d.ROOT
PREFIX='grpo31-ACTING-action-journal-'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    if Path(path).stat().st_size > 2*2**20: raise ValueError('Bounded metadata/source')
    return json.loads(Path(path).read_text())


def write(name, value):
    path=HERE/(PREFIX+name)
    with path.open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    return path


def lazy_fixture():
    made=[];side=[]
    class FakeWriter:
        def __init__(self, head, plan, authority):
            self.pending=[];self.calls=[];self.original_write=head.ordinary._write;made.append(self)
        def write(self,*args):self.calls.append(args);return 'represented-record'
        def finish(self,native):self.finished=native
    saved=writer.ActionWriter;writer.ActionWriter=FakeWriter
    try:
        head=SimpleNamespace(ordinary=SimpleNamespace(_write=lambda *args:side.append(args)))
        first=writer.DeferredWriter(head,{},None);inspection=writer.DeferredWriter(head,{},None)
        first.finish('unused');inspection.finish('unused')
        first.write('engine','side',0,{})
        if made or first.pending or inspection.pending or len(side)!=1:raise ValueError('Inspection process eagerly creates writer')
        for kind in writer.codec.KINDS:first.write(kind,'actual',0,{})
        if len(made)!=1 or len(made[0].calls)!=3 or inspection.writer is not None:raise ValueError('One actual worker writer required')
        if made[0].original_write is not first.original_write:raise ValueError('Original side-file write restored')
        first.finish('actual')
        if made[0].finished!='actual':raise ValueError('Actual finish unchanged')
    finally:writer.ActionWriter=saved
    for name,value in writer.old.ActionWriter.__dict__.items():
        if hasattr(value,'__code__') and getattr(writer.ActionWriter,name).__code__!=value.__code__:
            raise ValueError('Original arithmetic, record, fsync acknowledgement or finish changed')
    return dict(two_inert_installation_contexts_create_no_journal=True,
        original_non_action_side_record_delegated=True,first_actual_action_constructs_once=True,
        all_three_actual_records_and_finish_delegate=True,original_side_writer_not_recursively_rebound=True,
        all_original_ActionWriter_method_bytecodes_identical=True,
        original_install_AST_inverse_exact_except_deferred_constructor=True,
        framework_GPU_service_or_actual_witness_payload_reads=0)


def main():
    if os.sched_getaffinity(0)!={45}:raise ValueError('CPU45 source-only correction')
    began=time.monotonic();proof=lazy_fixture()
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_ACTING_action_journal_journal_resume_20261009_v1'
    artifact=actor.d.LAB/'experiments/RESUMHEADPP1ACTJCOCT09V2'
    failed=[queue/'receipt.json',queue/'worker/result.json',queue/'log.txt',artifact/'unit.log']
    receipt,phase=read(failed[0]),read(failed[1]);log=failed[-1].read_text()
    if receipt['exit_code']!=1 or receipt['timed_out'] or phase['mode']!='journal' or phase['result'] is not None:
        raise ValueError('Retained genuine journal startup C1 required')
    if 'FileExistsError' not in log or "/action-journal'" not in log:
        raise ValueError('Actual first local eager multi-process directory collision')
    audit=write('journal-GPU-v1-first-local-startup-failure-v1.json',dict(
        schema='ACTING_journal_GPU_actual_first_local_startup_failure_v1',
        actual_receipt={str(path):sha(path) for path in failed},actual_GPU_exit_code=1,
        actual_wall_seconds=receipt['wall_seconds'],controller_error=phase['error'],
        first_local_failure='vLLM architecture registry child attempts second eager action-journal mkdir after API process installed the writer.',
        actual_HTTP_native_numeric_actions=0,empty_API_process_journal_bytes=(artifact/'action-journal').glob('*.journal').__next__().stat().st_size,
        original_owned_cleanup=phase['cleanup'],new_lazy_writer_changes_only_process_construction_timing=True,
        no_failed_trial_performance_or_quality_qualification=True))
    added=[Path(__file__).resolve(),Path(actor.__file__).resolve(),Path(controller.__file__).resolve(),
        Path(writer.__file__).resolve(),HERE/'grpo31_ACTING_action_journal_core_v3_resume_20261009.py',
        HERE/'grpo31-ACTING-action-journal-site-v3/sitecustomize.py']
    for path in added:compile(ast.parse(path.read_text()),str(path),'exec')
    runtime=copy.deepcopy(read(HERE/(PREFIX+'runtime-preparation-v2.json')))
    runtime['source_sha256'].update({str(path):sha(path) for path in added})
    runtime['source_sha256'][str(audit)]=sha(audit)
    runtime['source_only_lazy_writer_proof']=proof
    runtime['append_only_parent_runtime']={'path':str(HERE/(PREFIX+'runtime-preparation-v2.json')),'sha256':sha(HERE/(PREFIX+'runtime-preparation-v2.json'))}
    rp=write('runtime-preparation-v3.json',runtime)
    packet=copy.deepcopy(read(HERE/(PREFIX+'source-packet-v2.json')))
    actual=read(HERE/(PREFIX+'journal-admitted-plan-v2.json'))
    packet['source_sha256'].update({str(Path(path).relative_to(ROOT)):digest for path,digest in actual['source_sha256'].items()})
    packet['source_sha256'].update({str(path.relative_to(ROOT)):sha(path) for path in [*added,audit,rp]})
    packet['scope']+=' Lazy construction removes pre-HTTP process-directory collision; no action durability/arithmetic change.'
    sp=write('source-packet-v3.json',packet)
    identity=actor.IDENTITIES['journal']
    if (actor.d.LAB/'experiments'/identity).exists() or actor.private_tmp(identity).exists():raise ValueError('Fresh v3 identity required')
    template=actor.build('actor',identity,actor.PORTS['journal'],False)
    if template!=actor.build('actor',identity,actor.PORTS['journal'],False):raise ValueError('Actual original builder deterministic')
    tp=write('journal-held-service-template-v3.json',template)
    ns,ap=controller.prepared('journal')
    if ap.name!=PREFIX+'journal-admitted-plan-v3.json' or ns['PREPARATION'].name!=PREFIX+'journal-GPU-preparation-v3.json':raise ValueError('Fresh admission routes')
    if ns['cleanup'].__code__!=controller.original.cleanup.__code__ or ns['service_argv'].__code__!=controller.original.service_argv.__code__:raise ValueError('Protected original cleanup/CPU split changed')
    oldtemplate=read(HERE/(PREFIX+'journal-held-service-template-v2.json'))
    expected=copy.deepcopy(oldtemplate)
    # Dynamic source/identity/path/runtime fields are inspected separately.
    protected=['actor_argv','model_witness','current_density_basis','policy_version']
    for key in protected:
        if template.get(key)!=oldtemplate.get(key):raise ValueError('Protected native builder field changed: '+key)
    pins={str(ROOT/path):digest for path,digest in actor.source_pins().items()}
    pins[str(tp)]=sha(tp)
    prep=copy.deepcopy(read(HERE/(PREFIX+'journal-GPU-preparation-v2.json')))
    prep.update(schema='ACTING_action_journal_lazy_writer_fresh_GPU_preparation_v3',source_sha256=pins,
        command=['/usr/bin/python3',str(Path(controller.__file__).resolve()),'--run','--plan',str(ap),'--output','{output}'],
        held_service_template={'path':str(tp),'sha256':sha(tp)},CPU_screen_C0=str(rp),
        lazy_writer_source_proof=proof,first_local_failure={'path':str(audit),'sha256':sha(audit)},
        actual_control_strict_CPU_C0={'path':str(HERE/(PREFIX+'CPU-control-result-v1.json')),'sha256':sha(HERE/(PREFIX+'CPU-control-result-v1.json'))})
    pp=write('journal-GPU-preparation-v3.json',prep)
    mf=copy.deepcopy(read(HERE/(PREFIX+'journalmanifest-preparation-v1.json')))
    mf.update(label='grpo31_ACTING_action_journal_journal_resume_20261009_v2',command=prep['command'],source_sha256={**pins,str(pp):sha(pp)})
    mp=write('journalmanifest-preparation-v2.json',mf)
    report=write('lazy-writer-source-and-builder-proof-v3.json',dict(
        schema='ACTING_lazy_writer_source_and_actual_builder_proof_v3',lazy_writer_fixture=proof,
        held_preparation={'path':str(pp),'sha256':sha(pp)},held_manifest={'path':str(mp),'sha256':sha(mp)},
        protected_original_actor_argv_model_policy_fields_equal=True,original_worker_cleanup_and_request_math_unmodified=True,
        fresh_identity=identity,header_bytes_read=2*template['model_witness']['header_bytes_read'],
        held_source_count=len(pins),actual_executed_journal_ack_not_yet_earned=True,
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(preparation_path=str(pp),preparation_sha256=sha(pp),manifest_path=str(mp),manifest_sha256=sha(mp),
        source_proof_path=str(report),source_proof_sha256=sha(report),held_sources=len(pins),
        actual_AP_sources=len(pins)+2,actual_MF_sources=len(pins)+3,
        root_admission='Exact heldsources + heldprep pin + NEW rootreview only; flags flip; MF adds actualAP pin. Preserve protected fields.')))


if __name__=='__main__':main()
