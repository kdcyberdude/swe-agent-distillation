"""Small source/runtime/archive/strict-state negatives; no actual pilot data."""
import copy
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
CHECKS=[]


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(dict(name=name,PASS=True))


def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):check(name,True)
    else:raise AssertionError('Expected rejection: '+name)


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));sys.path.insert(0,str(HERE))
    p=HERE/'e2b_softmax_resource_sft_readout_resume_20261008.py';spec=importlib.util.spec_from_file_location('softmax_reader_proof',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    old_sha=m.stats.sha;m.stats.sha=lambda path:'nativeSO'
    plan=dict(native_library=dict(path='/source/native.so',sha256='nativeSO'),candidate_library=dict(path='/source/candidate.so',sha256='candidateSO'))
    values=[dict(schema='e2b_softmax_forward_schedule_SFT_runtime_v1',rank=r,softmax_arm='forward_interleave',completed=True,
        candidate_active=r in (0,1,5),plan_sha256='plan',entry_sha256=m.ENTRY_SHA,capability=[12,0] if r in (0,1,5) else [8,9],
        original_extension_restored=True,original_selected_norm_delegations=1,original_SFT_source_forks=0,
        backward_arithmetic_native=True,cached_forward_arithmetic_native=True,automatic_promotion=False,
        actual_native_library=dict(path='/source/native.so',sha256='nativeSO'),calls={'forward_recompute':490} if r in (0,1,5) else {}) for r in range(6)]
    try:
        m.softmax_witnesses(values,'forward_interleave',plan,'plan');check('six architecture/nativeSO/FW-only witnesses accepted',True)
        native=copy.deepcopy(values)
        for v in native:v.update(softmax_arm='native',candidate_active=False,calls={})
        m.softmax_witnesses(native,'native',plan,'plan');check('native allsix no-call control accepted',True)
        for name,mutation in [('missing rank',lambda v:v.pop()),('SM89 candidate dispatch',lambda v:v[2].__setitem__('candidate_active',True)),
            ('changed nativeSO',lambda v:v[4]['actual_native_library'].__setitem__('sha256','foreign')),
            ('native backward changed',lambda v:v[0].__setitem__('backward_arithmetic_native',False)),
            ('cached forward changed',lambda v:v[1].__setitem__('cached_forward_arithmetic_native',False)),
            ('not restored',lambda v:v[5].__setitem__('original_extension_restored',False)),
            ('insufficient pass coverage',lambda v:v[1].__setitem__('calls',{'forward_recompute':1})),
            ('unexpected backward counter',lambda v:v[0]['calls'].__setitem__('backward',7))]:
            changed=copy.deepcopy(values);mutation(changed);reject(name,lambda:m.softmax_witnesses(changed,'forward_interleave',plan,'plan'))
        numerical=dict(full_elements=442352768,full_BF16_bytes_exact=True,mismatched_raw_BF16_elements=0,native_finite=True,candidate_finite=True,
            selected_native_equals_expected_bytes=True,selected_candidate_equals_expected_bytes=True)
        op=dict(schema='e2b_softmax_resource_readout_v1',status='ONE_RETAINED_SM120_ROW_SCHEDULING_DIAGNOSTIC_ADMITTED',**plan,
            numerical={'FW':copy.deepcopy(numerical),'BW':copy.deepcopy(numerical)})
        m.primitive(op,plan);check('original full442m bothFWBW primitive gates accepted',True)
        changed=copy.deepcopy(op);changed['numerical']['FW']['full_elements']-=1;reject('missing primitive row coverage',lambda:m.primitive(changed,plan))
        changed=copy.deepcopy(op);changed['numerical']['BW']['native_finite']=False;reject('nonfinite original control rejected',lambda:m.primitive(changed,plan))
        changed=copy.deepcopy(op);changed['candidate_library']['sha256']='foreign';reject('changed candidate binary rejected',lambda:m.primitive(changed,plan))
        state=dict(full_adapters=dict(bytes_equal=True),ranks=[dict(training_state=dict(bytes_equal=True),final_gradients=dict(bytes_equal=True),finite=True,parameter_count=100,Adam_step=6) for _ in range(6)])
        old_verify=m.joint.verify_states;m.joint.verify_states=lambda *args:state
        m.exact_states({}, {}, {});check('every fullstate bool gate accepted',True)
        for name,mutation in [('one adapter byte mismatch',lambda s:s['full_adapters'].__setitem__('bytes_equal',False)),
            ('one rank Adam mismatch',lambda s:s['ranks'][3]['training_state'].__setitem__('bytes_equal',False)),
            ('one UPDATE1gradient mismatch',lambda s:s['ranks'][1]['final_gradients'].__setitem__('bytes_equal',False))]:
            changed=copy.deepcopy(state);mutation(changed);m.joint.verify_states=lambda *args:changed
            reject(name,lambda:m.exact_states({}, {}, {}))
        m.joint.verify_states=old_verify
        # Full metadata-shaped admit exercises the actual receipt helper. Other
        # already-qualified parsers are replaced by tiny returned sentinels;
        # no new fixture or trajectory/state payload is opened.
        old_validate=m.joint.validate_receipt;old_archive=m.joint.archived;old_train=m.joint.verify_training
        old_runtime=m.selected.selected_runtime;old_read=m.stats.read;old_pin=m.pin
        directory=Path('/synthetic/e2b_softmax_forward_schedule_sft_resume_20261008_native_v2');path='/source/plan.json'
        preparation=dict(dispatch_admitted=False,default_off=True,hold_reason='Synthetic held',source_sha256={ '/source/native.so':'nativeSO','/source/candidate.so':'candidateSO','/source/operation.json':'op'},
            resources=dict(cpu_threads=26,worker_threads=4,max_ram_gib=208,timeout_seconds=90,max_gpu_memory_mib={'0':30720,'1':30720,'2':23552,'3':23552,'4':23552,'5':30720}),
            norm_arm='fused',softmax_arm='native',native_library=plan['native_library'],candidate_library=plan['candidate_library'],
            operation_readout=dict(path='/source/operation.json',sha256='op'),uuids=['UUID'+str(i) for i in range(6)],sft_arguments=[])
        review={'status':'synthetic_source_admitted'};reviewpin=dict(path='/source/review.json',sha256='review')
        executed=dict(preparation,dispatch_admitted=True,default_off=False,hold_reason=None,root_source_admission=reviewpin)
        executed['source_sha256']={**preparation['source_sha256'],'/source/preparation.json':'prep','/source/review.json':'review'}
        job=dict(label=directory.name,gpus=list(range(6)),kind='performance',environment={},diagnostic_timing=False,
            command=[str(m.ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',m.ENTRY,'--run','--plan',path,'--softmax-arm','native','--output','{output}'],
            source_sha256={**executed['source_sha256'],path:'plan'},**preparation['resources'])
        result={'uuids':preparation['uuids']};launch=dict(gpus=job['gpus'],uuids=preparation['uuids'],cores=list(range(26)),source_sha256=job['source_sha256'],
            environment={'CUDA_VISIBLE_DEVICES':','.join(preparation['uuids'])},command=[s.replace('{output}',str(directory/'worker')) for s in job['command']])
        receipt=dict(label=directory.name,exit_code=0,reason='completed',timed_out=False,gpus=job['gpus'],wall_seconds=27.,command=launch['command'])
        item=dict(path=directory,job=job,launch=launch,receipt=receipt,result=result,quality=None)
        prespec=dict(jobs={'native':str(directory)},manifests={'native':dict(path='manifest',sha256='manifest')},
            admitted_plans={'native':path},preparations={'native':dict(path='/source/preparation.json',sha256='prep')},
            admitted_plan_sha256={'native':'plan'},root_source_admission={'native':reviewpin},root_source_review_contract={'native':review},
            operation_readout=dict(path='/source/operation.json',sha256='op'),extra_predeclared_source_pins={})
        table={path:(executed,'plan'),reviewpin['path']:(review,'review'),'/source/operation.json':(op,'op')}
        m.joint.archived=lambda i,p:table[p];m.joint.verify_training=lambda *a:({}, [[]]*6,28);m.selected.selected_runtime=lambda *a:{}
        m.stats.read=lambda path:native[int(Path(path).name.split('rank')[1].split('.')[0])]
        m.pin=lambda v:job if v['path']=='manifest' else preparation
        m.stats.sha=lambda p:job['source_sha256'].get(str(p),'nativeSO') if '/sources/' not in str(p) else Path(p).name
        m.admit(item,'native',prespec);check('full synthetic source/receipt/argv/resource/native/runtime admission',True)
        for name,mutation in [('wrong SFT arm argv',lambda i:i['job']['command'].__setitem__(9,'forward_interleave')),
            ('resource receipt failure',lambda i:i['receipt'].__setitem__('resource_violation','cap')),
            ('launch source missing',lambda i:i['launch'].__setitem__('source_sha256',{})),
            ('actual timing cap failure',lambda i:i['receipt'].__setitem__('wall_seconds',91.)),
            ('heldout work forbidden',lambda i:i.__setitem__('quality',{}))]:
            changed=copy.deepcopy(item);mutation(changed);reject(name,lambda:m.admit(changed,'native',prespec))
        m.joint.validate_receipt=old_validate;m.joint.archived=old_archive;m.joint.verify_training=old_train
        m.selected.selected_runtime=old_runtime;m.stats.read=old_read;m.pin=old_pin
        sample=dict(launch=dict(started_utc='2026-10-08T15:00:00+00:00'),receipt=dict(finished_utc='2026-10-08T15:00:27+00:00',wall_seconds=27.),result=dict(measured_loop=dict(seconds=10.)))
        timeline=m.timeline(sample,dict(created_utc='2026-10-08T14:00:00+00:00'))
        check('preparation/launch/worker delays explicitly separated',timeline['prepared_to_launch_seconds']==3600. and timeline['launch_to_receipt_seconds']==27. and timeline['queue_enqueue_timestamp'] is None)
        reject('impossible launch chronology',lambda:m.timeline(sample,dict(created_utc='2026-10-08T16:00:00+00:00')))
    finally:m.stats.sha=old_sha
    check('no framework/array imports',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')))
    value=dict(schema='e2b_softmax_forward_SFT_readout_CPU_proof_v1',status='PASS',checks=CHECKS,
        actual_new_pilot_sources_receipts_rows_states_or_metrics_read=False,
        reused_helpers='Original receipt/training/rawenergy/42row/full100adapter/6rank400Adam100UPDATE1 finite byte parsers and complete selected norm/compact/pointer runtime guards; no successful old readout repeated.',
        scope='Tiny runtime/strictstate/archive-metadata-shaped synthetic proof. Complete tensor/header and rawloop algorithms remain pinned original helpers; actual comparison requires root admission.',
        source_sha256={str(p):old_sha(p) for p in (Path(__file__),p,Path(m.selected.__file__))},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0))
    out=HERE/'e2b-softmax-resource-sft-readout-resume-20261008-CPU-proof-v1.json'
    with out.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),path=str(out),sha256=old_sha(out),CPU_resources=value['CPU_resources'])))


if __name__=='__main__':main()
