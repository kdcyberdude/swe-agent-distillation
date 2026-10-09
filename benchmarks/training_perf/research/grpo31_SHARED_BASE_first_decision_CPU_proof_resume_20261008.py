"""Bounded stdlib positive source execution; never launch a service or HTTP call."""
import argparse
import builtins
import copy
import dis
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import CodeType, FunctionType, SimpleNamespace
import urllib.request

import grpo31_SHARED_BASE_first_decision_resume_20261008 as worker


def bound(function, changes):
    value = FunctionType(function.__code__, dict(function.__globals__, **changes), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__; return value


def require(condition, message):
    if not condition: raise ValueError(message)


def run():
    began = time.monotonic(); require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Source-only CPU45')
    operand = worker.operand(); plan = json.loads(worker.PREPARATION.read_text()); scope = worker.scope
    template = json.loads(worker.TEMPLATE.read_text())
    require(template == worker.service.build('actor', template['id'], template['resource_request']['ports'][0], False), 'Actual full original PP1 template build equality')
    require(scope['CAPACITY_SECONDS'] == 50 and scope['SHORT_SECONDS'] == 180
        and template['resource_request']['timeout_seconds'] == 3300
        and template['resource_request']['timeout_stop_seconds'] == 30, 'Original full-capacity/one-owner lifetime and diagnostic resource contract')
    missing = []
    def scan(code, namespace, label):
        for item in dis.get_instructions(code):
            if item.opname == 'LOAD_GLOBAL' and item.argval not in namespace and not hasattr(builtins, item.argval): missing.append(label + ':' + str(item.argval))
        for value in code.co_consts:
            if isinstance(value, CodeType): scan(value, namespace, label + '/' + value.co_name)
    for name, function in scope.items():
        if isinstance(function, FunctionType): scan(function.__code__, {**function.__globals__, 'admitted_plan': 'DEFERRED_REAL_ADMIT_BEFORE_EXECUTE'}, name)
    scan(worker.summary_request_body.__code__, worker.summary_request_body.__globals__, 'actual_SUMMARY_request')
    require(not missing, 'All actual namespace/nested globals resolve: ' + repr(missing))
    seen = dict(writes=[], commands=[], HTTP_boundary=[], raw=[])
    class PassiveBytes(io.BytesIO):
        def __exit__(self, *args): seen['raw'].append(self.getvalue()); return False
    class PassivePath(type(Path())):
        def mkdir(self, *args, **kwargs): pass
        def open(self, mode='r', *args, **kwargs):
            if mode == 'xb': return PassiveBytes()
            return super().open(mode, *args, **kwargs)
    class BeforeHTTP(BaseException): pass
    def HTTP_boundary(call, timeout):
        require(call.data == operand['request_body_utf8'].encode() and timeout == 175, 'Actual protected original wire body and bounded HTTP timeout')
        seen['HTTP_boundary'].append(dict(bytes=len(call.data), timeout=timeout)); raise BeforeHTTP()
    d = SimpleNamespace(**{key: value for key, value in vars(worker.service.d).items() if not key.startswith('__')})
    actual_read = d.read
    d.preflight = lambda *_: dict(diagnostic_role='actor', resource_request=dict(ports=[8091]))
    d.read = lambda _: json.loads(operand['request_body_utf8'])
    d.write = lambda path, value: seen['writes'].append((str(path), value))
    request = bound(worker.summary_request_body, dict(d=d, Path=PassivePath, owned=lambda *_: {'SOURCE_FIXTURE_ONLY': True},
        urllib=SimpleNamespace(request=SimpleNamespace(Request=urllib.request.Request, urlopen=HTTP_boundary))))
    try: request(PassivePath('/SOURCE_ONLY/manifest.json'), PassivePath('/SOURCE_ONLY/summary'), body_path=Path('/SOURCE_ONLY/body'))
    except BeforeHTTP: pass
    else: raise ValueError('Actual request must reach controlled HTTP boundary')
    require(seen['raw'] == [operand['request_body_utf8'].encode()], 'Actual request raw bytes remain unchanged')
    cli = []
    passive_resource = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS, setrlimit=lambda *args: cli.append(('AS', args)))
    passive_signal = SimpleNamespace(SIGALRM=14, signal=lambda *_: None, alarm=lambda *_: None)
    with tempfile.TemporaryDirectory(prefix='grpo31-shared-BASE-source-') as temporary:
        base = Path(temporary); saved = sys.argv
        context = dict(scope, admit=lambda *_: {'SOURCE_FIXTURE_ONLY': True}, execute=lambda path: cli.append(('execute', str(path))))
        service = SimpleNamespace(request=lambda *args, **kwargs: cli.append(('capacity', args, kwargs)))
        def SUMMARY(manifest, output, body):
            require(body.read_bytes() == operand['request_body_utf8'].encode(), 'Actual SUMMARY CLI body path')
            cli.append(('summary', str(manifest), str(output)))
        main = bound(worker.main, dict(scope=context, service=service, resource=passive_resource, signal=passive_signal, summary_request=SUMMARY))
        try:
            sys.argv=['SOURCE_ONLY']; main(); require(cli == [], 'Default-off performs no resource/admission/request')
            for kind in ('capacity', 'summary'):
                sys.argv=['SOURCE_ONLY','--run','--request-kind',kind,'--manifest',str(base/'manifest.json'),'--output',str(base/kind)]; main()
            sys.argv=['SOURCE_ONLY','--run','--plan',str(worker.ACTUAL),'--output',str(base/'worker')]; main()
        finally: sys.argv=saved
        admitted = bound(scope['admit'], dict(d=SimpleNamespace(read=lambda path: ({**plan, 'default_off':False, 'dispatch_admitted':True,
            'root_source_admission':{'path':'SOURCE_FIXTURE_REVIEW','sha256':'SOURCE_FIXTURE_PIN'}} if path == worker.ACTUAL else plan),
            require=require, sha=lambda *_:'SOURCE_FIXTURE_PIN'), PREPARATION=worker.PREPARATION))
        # Actual protected-field/source gate remains retained; this fixture tests its path rejection only.
        try: admitted(base/'wrong-plan.json')
        except ValueError: pass
        else: raise ValueError('Wrong actual admission path must reject')
    negatives=[]
    actual_scope=worker.scope
    with tempfile.TemporaryDirectory(prefix='grpo31-shared-SUMMARY-negatives-') as temporary:
        body=Path(temporary)/'body.json'; body.write_bytes(operand['request_body_utf8'].encode()+b' ')
        SUMMARY=bound(worker.summary_request, dict(scope={'admit':lambda *_:None}))
        try: SUMMARY(Path('/SOURCE_ONLY/manifest.json'),Path('/SOURCE_ONLY/summary'),body)
        except ValueError as error: negatives.append(str(error))
        else: raise ValueError('Altered original SUMMARY bytes must reject')
    require([item[0] for item in cli].count('capacity') == [item[0] for item in cli].count('summary') == [item[0] for item in cli].count('execute') == 1,
        'Actual defaultoff/run/capacity/SUMMARY CLI branch positive')
    require(not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton','litellm')), 'No framework import')
    rss=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    require(rss <= 128*1024**2 and time.monotonic()-began < 60, 'Source-only resource budget')
    report=dict(status='PASS', schema='grpo31_shared_BASE_first_decision_source_positive_proof_v1',
        proof_source=dict(path=str(Path(__file__).resolve()),sha256=worker.sha(__file__)),
        controller_inverse_seams=worker.controller_source_seams, SUMMARY_request_inverse_seams=worker.SUMMARY_request_source_seams,
        actual_service_build_complete_template_equality=True, actual_SUMMARY_request_body_and_guard_through_HTTP_boundary=True,
        actual_defaultoff_run_capacity_SUMMARY_CLI_positive=True, all_actual_nested_globals_resolved=True,
        actual_admission_source_archives_and_GPU_lease_remain_required=True, wrong_body_or_admission_negatives=negatives,
        first_draft_import_failure_retained=dict(path=str(worker.HERE/(worker.PREFIX+'-source-import-failure-v1.json'))),
        GPU_HTTP_Docker_framework_calls=0, numerical_or_quality_qualified=False,
        CPU_resources=dict(affinity=[45],peak_RSS_bytes=rss,wall_seconds=time.monotonic()-began))
    output=worker.HERE/(worker.PREFIX+'-CPU-source-proof-v1.json')
    with output.open('x') as stream: json.dump(report,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(dict(path=str(output),sha256=worker.sha(output),CPU_resources=report['CPU_resources'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run: run();return
    print('DEFAULT_OFF')


if __name__=='__main__':main()
