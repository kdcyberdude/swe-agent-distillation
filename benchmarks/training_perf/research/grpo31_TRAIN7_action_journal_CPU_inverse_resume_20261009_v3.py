"""Exact v3 metadata inverses and a retained-failure capacity CLI regression."""
import ast
import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType
import grpo31_TRAIN7_action_journal_prepare_resume_20261009_v3 as packet
import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v2 as failed_worker

H=packet.H
PREFIX=packet.PREFIX
require=packet.require

def main():
    began=time.monotonic()
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44 source-only supplement')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Source supplement180s')));signal.alarm(180)
    inverses={}
    changes={
        'service':[('runtime-preparation-v2.json','runtime-preparation-v3.json'),
            ('RESUMHEADPP1TRAIN7JOURNALE2OCT09B','RESUMHEADPP1TRAIN7JOURNALE2OCT09C'),
            ('RESUMFROZENTRAIN7JOURNALE2OCT09B','RESUMFROZENTRAIN7JOURNALE2OCT09C')],
        'readout':[('action_journal_supervisor_resume_20261009_v2','action_journal_supervisor_resume_20261009_v3'),
            ("action_journal_resume_20261009_v2'","action_journal_resume_20261009_v3'"),
            ("PREFIX+'-manifest-preparation-v2.json'","PREFIX+'-manifest-preparation-v3.json'"),
            ("'-admitted-plan-v2.json'","'-admitted-plan-v3.json'"),
            ("item.value='-preparation-v2.json'","item.value='-preparation-v3.json'")],
        'supervisor':[('action_journal_service_resume_20261009_v2','action_journal_service_resume_20261009_v3'),
            ("PREFIX+'-preparation-v2.json'","PREFIX+'-preparation-v3.json'"),
            ("PREFIX+'-admitted-plan-v2.json'","PREFIX+'-admitted-plan-v3.json'")]
    }
    for role,seams in changes.items():
        before=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_v2.py')
        after=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_v3.py')
        restored=after.read_text()
        for old,new in seams:
            require(restored.count(new)==1,'Exactly one metadata route: '+new)
            restored=restored.replace(new,old)
        if role=='supervisor':
            original_tree=ast.parse(before.read_text());restored_tree=ast.parse(restored)
            original_main=next(node for node in original_tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
            index=next(i for i,node in enumerate(restored_tree.body) if isinstance(node,ast.FunctionDef) and node.name=='main')
            restored_tree.body[index]=copy.deepcopy(original_main)
            require(ast.dump(restored_tree,include_attributes=False)==ast.dump(original_tree,include_attributes=False),
                'Entire supervisor outside reviewed main function inverse exact')
        else:require(restored==before.read_text(),'Entire source inverse exact: '+role)
        inverses[role]={'before':packet.link(before),'after':packet.link(after),'metadata_seams':len(seams),
            'entire_inverse_exact_outside_reviewed_capacity_main':True}
    captured=[];original_factory=packet.worker.FunctionType
    def factory(code,*args,**kwargs):captured.append(code);return FunctionType(code,*args,**kwargs)
    saved_argv=sys.argv
    try:
        packet.worker.FunctionType=factory
        sys.argv=['SOURCE_V3_DEFAULT_OFF']
        with contextlib.redirect_stdout(io.StringIO()):packet.worker.main()
    finally:packet.worker.FunctionType=original_factory;sys.argv=saved_argv
    require(len(captured)==1,'One complete original argparse function')
    original=packet.worker.prior.prior.prior.main.__code__;candidate=captured[0]
    changed=[index for index,(before,after) in enumerate(zip(original.co_consts,candidate.co_consts)) if before!=after]
    require(len(changed)==1 and type(original.co_consts[changed[0]]) is int and original.co_consts[changed[0]]==0
        and candidate.co_consts[changed[0]]==2,'Capacity branch constant is the sole complete CLI change')
    constants=list(candidate.co_consts);constants[changed[0]]=0
    require(candidate.replace(co_consts=tuple(constants))==original and candidate.co_code==original.co_code,
        'Exact whole original CLI code/defaults/math/body inverse')
    calls=[];saved_request=packet.service.request
    def passive_request(manifest,output,capacity=False):calls.append({'manifest':str(manifest),'output':str(output),'capacity':capacity})
    try:
        packet.service.request=passive_request
        sys.argv=['ACTUAL_CAPACITY_CLI','--capacity','--manifest','/INERT-SOURCE/manifest.json','--output','/INERT-SOURCE/capacity']
        try:failed_worker.main()
        except ValueError as error:require(str(error)=='Only original earned-prefix2 pending epoch2','Exact retained v2 first-local failure reproduced')
        else:raise ValueError('Retained v2 capacity routing failure did not reproduce')
        require(not calls,'Failed v2 route reaches no request')
        packet.worker.main()
        require(calls==[{'manifest':'/INERT-SOURCE/manifest.json','output':'/INERT-SOURCE/capacity','capacity':True}],
            'Actual v3 capacity CLI traverses real prepared2 namespace to the intended new service request')
    finally:packet.service.request=saved_request;sys.argv=saved_argv
    result=packet.write(H/(PREFIX+'-CPU-source-inverse-supplement-v3.json'),{
        'schema':'TRAIN7_journal_capacity_route_source_inverse_v3','status':'PASS','source_inverses':inverses,
        'complete_original_argparse_bytecode_and_code_inverse_exact':True,'sole_original_CLI_constant_change':{'index':changed[0],'before':0,'after':2},
        'actual_v2_failure_reproduced_before_request':True,'actual_v3_real_prepared_namespace_capacity_request_routed':calls,
        'old_sources_receipts_preparations_untouched':True,'GPU_HTTP_services_framework_model_or_queue_calls':0,
        'supplement_source':packet.link(Path(__file__)),
        'CPU':{'affinity':[44],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'seconds':time.monotonic()-began,
            'proc_status':{line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))}}})
    guide=packet.read(H/(PREFIX+'-root-admission-guide-v5.json'))
    guide.update(schema='TRAIN7_original_epoch2_action_journal_capacity_route_root_admission_v6',
        previous_guide=packet.link(H/(PREFIX+'-root-admission-guide-v5.json')),source_inverse_and_actual_capacity_regression=result,
        root_supplementary_source_pins={str(Path(__file__).resolve()):packet.sha(__file__),result['path']:result['sha256']},
        root_admission_does_not_replace_any_protected_held_field=True)
    guide_link=packet.write(H/(PREFIX+'-root-admission-guide-v6.json'),guide)
    print(json.dumps({'guide':guide_link,'source_inverse_supplement':result,'GPU_preparation':guide['GPU_preparation'],
        'GPU_manifest_preparation':guide['GPU_manifest_preparation']}))

if __name__=='__main__':main()
