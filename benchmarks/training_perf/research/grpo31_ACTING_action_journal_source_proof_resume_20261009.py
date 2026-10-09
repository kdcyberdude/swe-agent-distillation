"""Bounded synthetic fsync-failure/order proof and complete wrapper source pins."""
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace

import grpo31_ACTING_action_journal_writer_v2_resume_20261009 as writer
import grpo31_ACTING_action_journal_service_v2_resume_20261009 as service
import grpo31_ACTING_action_journal_controller_v2_resume_20261009 as controller

HERE = Path(__file__).resolve().parent


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exercise(fail):
    real_os = writer.install.__globals__['os']; state = {'target':None,'action_fsync_calls':0}
    class OS:
        def __getattr__(self, name): return getattr(real_os, name)
        def fsync(self, fd):
            if fd == state['target']:
                state['action_fsync_calls'] += 1
                if fail: raise OSError('SOURCE_ONLY_INJECTED_FSYNC_FAILURE')
            return real_os.fsync(fd)
    namespace = writer.install.__globals__; saved = namespace['os']; previous = os.environ.get('INVOCATION_ID')
    namespace['os'] = OS(); os.environ['INVOCATION_ID'] = 'SOURCE_ONLY_SYNTHETIC_NOT_NATIVE'
    try:
        with tempfile.TemporaryDirectory(prefix='grpo31-ACTING-action-journal-source-only-',dir=HERE) as folder:
            artifact = Path(folder); (artifact/'capture').mkdir(mode=0o700)
            (artifact/'manifest.json').write_text('{}'); authority = artifact/'authority.json'; authority.write_text('{}')
            head = SimpleNamespace(_artifact=artifact,_manifest={'source_sha256':{}},BASE_SHA='0'*64,BASIS='SOURCE_ONLY',
                ordinary=SimpleNamespace(_write=lambda *args: (_ for _ in ()).throw(ValueError('Unexpected side receipt'))))
            w = writer.ActionWriter(head, {'request_body_sha256':'0'*64,'CPU_screen_C0':'SOURCE_ONLY'}, authority)
            state['target'] = w.fd; native = 'SOURCE_ONLY_NATIVE_KEY'
            common = dict(pid=os.getpid(),native_request_id=native,position=0)
            raw = dict(common,selected_token_id=7,current_native_logprob=-.5)
            name = w.write('current-head-raw',native,0,raw)
            if w.acked != 0 or len(w.pending) != 1 or not (artifact/'capture'/name).is_file(): raise ValueError('Raw staging/visibility order changed')
            w.write('worker',native,0,dict(common,sampled_token_id=7))
            committed = dict(raw,raw_current_receipt=name,raw_current_receipt_sha256=sha(artifact/'capture'/name))
            error = None
            try: w.write('current-head-worker',native,0,committed)
            except OSError as exc: error = str(exc)
            if fail:
                if error != 'SOURCE_ONLY_INJECTED_FSYNC_FAILURE' or w.acked != 0 or len(w.pending) != 3:
                    raise ValueError('Unsuccessful fsync advanced external-ready acknowledgement')
                try: w.finish(native)
                except ValueError: pass
                else: raise ValueError('Failed action produced a completed marker')
                if list((artifact/'action-journal').glob('completed-*.json')): raise ValueError('Failed fsync marker fabricated')
                os.close(w.fd)
            else:
                if error or w.acked != 1 or w.pending: raise ValueError('Successful fsync did not complete exactly one action')
                w.finish(native)
                ack = json.loads((artifact/'action-journal'/('completed-'+str(os.getpid())+'.json')).read_text())
                if ack['successful_action_fsync_ack_count'] != 1 or ack['binding']['invocation_id'] != 'SOURCE_ONLY_SYNTHETIC_NOT_NATIVE':
                    raise ValueError('Executed invocation marker not bound')
            return dict(injected_failure=fail, action_fsync_calls=state['action_fsync_calls'], acknowledged_actions=w.acked)
    finally:
        namespace['os'] = saved
        if previous is None: os.environ.pop('INVOCATION_ID',None)
        else: os.environ['INVOCATION_ID'] = previous


def main():
    if os.sched_getaffinity(0) != {45}: raise ValueError('Bounded CPU45 source-only proof')
    began = time.monotonic(); results = [exercise(True),exercise(False)]
    names = ['grpo31_ACTING_action_journal_'+part+'_resume_20261009.py' for part in ('writer','core','service','controller','prepare')]
    names.extend(['grpo31-ACTING-action-journal-site-v1/sitecustomize.py',
        'grpo31_ACTING_action_journal_prepare_v2_resume_20261009.py',Path(__file__).name])
    sources = {str(HERE/name):sha(HERE/name) for name in names}
    for mode in service.IDENTITIES:
        ns,_ = controller.prepared(mode)
        if ns['cleanup'].__code__ != controller.original.cleanup.__code__ or ns['service_argv'].__code__ != controller.original.service_argv.__code__:
            raise ValueError('Protected owner/CPU routing differs')
    path = HERE/'grpo31-ACTING-action-journal-writer-source-proof-and-supplement-v1.json'
    with path.open('x') as stream:
        json.dump(dict(schema='ACTING_action_journal_source_only_callback_fsync_proof_v1',source_sha256=sources,
            synthetic_only_results=results, actual_native_or_retained_record_reads=0,
            fsync_failure_retains_pending_and_cannot_emit_completion_marker=True,
            marker_uses_actual_executed_invocation_PID_and_post_fsync_memory_counter=True,
            original_q_CURRENT_math_source_and_terminal_code_unchanged=True,
            full_runtime_source_supplement_required_in_root_AP_and_MF=True,
            mathematical_native_or_GPU_performance_qualification=False,
            CPU=dict(affinity=[45],seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),stream,sort_keys=True,indent=2)
        stream.write('\n')
    print(json.dumps(dict(proof_sha256=sha(path),supplement_source_count=len(sources))))


if __name__ == '__main__': main()
