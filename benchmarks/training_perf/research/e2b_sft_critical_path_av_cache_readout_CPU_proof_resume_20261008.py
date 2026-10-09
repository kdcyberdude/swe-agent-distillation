"""Tiny synthetic AV runtime and complete metadata-shaped receipt/archive proof."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e2b_sft_critical_path_av_cache_readout_resume_20261008 as m


def prove():
    checks=[]
    def check(name,value=True):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,TypeError):checks.append(name)
        else:raise AssertionError('Expected rejection: '+name)
    source=(HERE.parent/'selective_checkpointing.py').read_bytes();digest=hashlib.sha256(source).hexdigest()
    config=json.loads((m.ROOT/'models/gemma-4-E2B-it/config.json').read_text())
    saved_sha=m.stats.sha;saved_archived=m.joint.archived
    with tempfile.TemporaryDirectory(prefix='e2b-av-reader-proof-') as temp:
        directory=Path(temp);(directory/'sources').mkdir();(directory/'sources'/digest).write_bytes(source)
        plan=dict(cache_source='original_SAC',uuids=['UUID'+str(r) for r in range(6)])
        reports=[];values=[]
        for rank in range(6):
            active=rank in (0,1,5);rows=[];records=[];av=dict(saved_calls=245,reused_calls=245,saved_output_bytes=0,avoided_matrix_flops=0)
            projections={str(i):['gate_proj','up_proj','down_proj'] if active or i<15 or i%2==0 else ['down_proj'] for i in range(35)}
            total=dict(saved_calls=0,reused_calls=0,saved_output_bytes=0,avoided_matrix_flops=0)
            for rep in range(7):
                tokens=7437+rep
                widths=[1536 if name=='down_proj' else (6144 if i<15 else 12288) for i,names in enumerate(projections.values()) for name in names]
                costs=dict(saved_calls=len(widths),reused_calls=len(widths),saved_output_bytes=2*tokens*sum(widths),
                    avoided_matrix_flops=sum(2*tokens*1536*(6144 if i<15 else 12288) for i,names in enumerate(projections.values()) for _ in names))
                for key,value in costs.items():total[key]+=value
                rows.append(dict(input_tokens=tokens,checkpoint_cache_observation=costs,peak_allocated_bytes=20*2**30,peak_reserved_bytes=21*2**30))
                if active:
                    for kind in config['text_config']['layer_types']:
                        width=256 if kind=='sliding_attention' else 512
                        records.append(dict(ordinal=len(records),tokens=tokens,width=width,probability_shape=[8,tokens,tokens],
                            probability_stride=[tokens*tokens,tokens,1],value_shape=[8,tokens,width],value_stride=[0,width,1],
                            output_shape=[8,tokens,width],output_stride=[tokens*width,width,1],dtype='torch.bfloat16',output_bytes=16*tokens*width,is_recompute=False))
                        av['saved_output_bytes']+=16*tokens*width;av['avoided_matrix_flops']+=16*tokens*tokens*width
            metadata=dict(mode='mlp_window_capacity',layer_indices=list(range(35)),projections=projections,device_capacity_bytes=(32 if active else 24)*2**30,counts=total)
            avmeta=dict(counts=av,records=records,scope='Only original BF16 attention AV bmm outputs; original MLP selectors/counts unchanged',output_dtype='torch.bfloat16',cast_or_clone_added=False) if active else None
            if active:metadata['attention_av_cache']=avmeta
            reports.append(dict(rows=rows,checkpoint_cache=metadata))
            values.append(dict(schema='e2b_sft_attention_av_cache_runtime_v1',rank=rank,cache_arm='av',completed=True,candidate_active=active,configure_calls=1,
                capability=[12,0] if active else [8,9],UUID=plan['uuids'][rank],plan_sha256='plan',entry_sha256=m.ENTRY_SHA,
                original_configure_restored=True,original_SFT_source_forks=0,original_SAC_source_sha256=digest,
                executed_SAC_source_fork_sha256=hashlib.sha256(m.cache.fork_source(source.decode()).encode()).hexdigest() if active else None,
                NCCL_closed=True,cast_or_clone_added=False,automatic_promotion=False,peak_allocated_GPU_bytes=20*2**30,peak_reserved_GPU_bytes=21*2**30,
                wall_seconds=27.,attention_av_cache=avmeta))
        item=dict(path=directory,job=dict(source_sha256={'original_SAC':digest}),result=dict(per_rank=reports))
        summary=m.cache_witnesses(item,'av',plan,'plan',values,config)
        check('six represented source/runtime witnesses and original MLP counts accepted',len(summary)==6 and sum(v['AV_counts']['saved_calls'] for v in summary)==735)
        native_item=copy.deepcopy(item);native_values=copy.deepcopy(values)
        for report,value in zip(native_item['result']['per_rank'],native_values):
            report['checkpoint_cache'].pop('attention_av_cache',None)
            value.update(cache_arm='native',candidate_active=False,executed_SAC_source_fork_sha256=None,attention_av_cache=None)
        m.cache_witnesses(native_item,'native',plan,'plan',native_values,config);check('matched native and unchanged SM89 routes accepted')
        for name,mutation in [('wrong architecture',lambda i,v:v[0].__setitem__('capability',[8,9])),
            ('SM89 AV cache',lambda i,v:v[2].__setitem__('candidate_active',True)),
            ('missing replay',lambda i,v:v[1]['attention_av_cache']['counts'].__setitem__('reused_calls',244)),
            ('unexpected save',lambda i,v:v[5]['attention_av_cache']['counts'].__setitem__('saved_calls',246)),
            ('FP32 output',lambda i,v:v[0]['attention_av_cache']['records'][0].__setitem__('dtype','torch.float32')),
            ('wrong stride',lambda i,v:v[0]['attention_av_cache']['records'][1].__setitem__('value_stride',[1,256,1])),
            ('wrong global headwidth',lambda i,v:v[1]['attention_av_cache']['records'][4].__setitem__('width',256)),
            ('wrong probability tokens',lambda i,v:v[1]['attention_av_cache']['records'][35].__setitem__('tokens',7400)),
            ('unrestored method',lambda i,v:v[0].__setitem__('original_configure_restored',False)),
            ('changed sourcefork',lambda i,v:v[1].__setitem__('executed_SAC_source_fork_sha256','wrong')),
            ('live NCCL',lambda i,v:v[5].__setitem__('NCCL_closed',False)),
            ('unexpected MLP replay deletion',lambda i,v:i['result']['per_rank'][1]['rows'][0]['checkpoint_cache_observation'].__setitem__('reused_calls',104)),
            ('warmup memory excess despite safe final peak',lambda i,v:i['result']['per_rank'][1]['rows'][0].__setitem__('peak_reserved_bytes',31*2**30))]:
            changed,changed_values=copy.deepcopy((item,values));mutation(changed,changed_values)
            reject(name,lambda:m.cache_witnesses(changed,'av',plan,'plan',changed_values,config))
        # Complete admission-shaped archive/launcher/resource test uses the real
        # receipt gate; already qualified tensor/loop/runtime parsers are stubbed.
        old_pin=m.pin;old_training=m.joint.verify_training;old_runtime=m.previous.selected.selected_runtime
        old_softmax=m.previous.softmax_witnesses;old_primitive=m.previous.primitive;old_cache=m.cache_witnesses;old_read=m.stats.read
        resources=dict(cpu_threads=26,worker_threads=4,max_ram_gib=208,timeout_seconds=90,max_gpu_memory_mib={str(r):30720 if r in (0,1,5) else 23552 for r in range(6)})
        prepared=dict(default_off=True,dispatch_admitted=False,hold_reason='Held',resources=resources,source_sha256={'original_SAC':digest,'operation':'op'},
            cache_arm='av',cache_source='original_SAC',norm_arm='fused',softmax_arm='forward_interleave',uuids=plan['uuids'],sft_arguments=[],operation_readout=dict(path='operation',sha256='op'))
        reviewpin=dict(path='review',sha256='review');review={'status':'root_source_admitted'}
        admitted=copy.deepcopy(prepared);admitted.update(default_off=False,dispatch_admitted=True,hold_reason=None,root_source_admission=reviewpin)
        admitted['source_sha256'].update({'preparation':'prep','review':'review'})
        job=dict(label=directory.name,kind='performance',gpus=list(range(6)),environment={},diagnostic_timing=False,dispatch_allowed=True,
            command=[str(m.ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',m.ENTRY,'--run','--plan','actualplan','--cache-arm','av','--output','{output}'],
            source_sha256={**admitted['source_sha256'],'actualplan':'plan'},**resources)
        launch=dict(gpus=job['gpus'],source_sha256=job['source_sha256'],uuids=plan['uuids'],cores=list(range(26)),
            command=[s.replace('{output}',str(directory/'worker')) for s in job['command']],environment=dict(CUDA_VISIBLE_DEVICES=','.join(plan['uuids'])))
        receipt=dict(label=directory.name,gpus=job['gpus'],exit_code=0,reason='completed',timed_out=False,wall_seconds=27.,command=launch['command'])
        synthetic=dict(path=directory,job=job,launch=launch,receipt=receipt,result=dict(uuids=plan['uuids']),quality=None)
        prespec=dict(jobs={'av':str(directory)},manifests={'av':dict(path='manifest',sha256='manifest')},admitted_plans={'av':'actualplan'},
            preparations={'av':dict(path='preparation',sha256='prep')},admitted_plan_sha256={'av':'plan'},root_source_admission={'av':reviewpin},root_source_review_contract={'av':review},extra_predeclared_source_pins={})
        table={'actualplan':(admitted,'plan'),'review':(review,'review'),'operation':({},'op'),str(m.ROOT/'models/gemma-4-E2B-it/config.json'):(config,'config')}
        try:
            m.joint.archived=lambda i,p:table[p];m.pin=lambda p:job if p['path']=='manifest' else prepared
            m.stats.sha=lambda p:Path(p).name;m.stats.read=lambda p:{}
            m.joint.verify_training=lambda *a:({}, [[]]*6,28);m.previous.selected.selected_runtime=lambda *a:{}
            m.previous.softmax_witnesses=lambda *a:None;m.previous.primitive=lambda *a:None;m.cache_witnesses=lambda *a:[]
            m.admit(synthetic,'av',prespec);check('complete synthetic actual manifest/receipt/archive/command/plan resource admission')
            for name,mutation in [('worker timeout',lambda i:i['receipt'].__setitem__('wall_seconds',91.)),
                ('heldout repeats',lambda i:i.__setitem__('quality',{})),('unbound launch source',lambda i:i['launch'].__setitem__('source_sha256',{})),
                ('diagnostic timing',lambda i:i['job'].__setitem__('diagnostic_timing',True)),('wrong CLI cache arm',lambda i:i['job']['command'].__setitem__(9,'native'))]:
                changed=copy.deepcopy(synthetic);mutation(changed);reject(name,lambda:m.admit(changed,'av',prespec))
        finally:
            m.pin=old_pin;m.joint.archived=saved_archived;m.joint.verify_training=old_training;m.previous.selected.selected_runtime=old_runtime
            m.previous.softmax_witnesses=old_softmax;m.previous.primitive=old_primitive;m.cache_witnesses=old_cache;m.stats.read=old_read;m.stats.sha=saved_sha
    result=subprocess.run([sys.executable,str(Path(m.__file__))],capture_output=True,text=True,timeout=10,check=True)
    check('real default-off CPU CLI no payload/framework',json.loads(result.stdout)==dict(status='DEFAULT_OFF',GPU_calls=0,payload_reads=0,framework_imports=0))
    check('stdlib proof only',not any(n in sys.modules for n in ('torch','numpy','transformers','triton')))
    return checks


if __name__=='__main__':
    os.sched_setaffinity(0,{47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    checks=prove();value=dict(schema='e2b_attention_AV_cache_readout_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_affinity=[47],GPU_calls=0,framework_imports=0,
        actual_future_pilot_rows_states_or_metrics_read=False,scope='Tiny new-cache witness and complete metadata-shaped synthetic admission; unchanged full-state/rawenergy/selectedNorm+softmax parsers retain their existing source and successful proofs.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(m.__file__),Path(m.previous.__file__),Path(m.cache.__file__))})
    path=HERE/'e2b-sft-critical-path-av-cache-readout-resume-20261008-CPU-proof-v1.json'
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=value['status'],checks=len(checks),wall=value['wall_seconds'],RSS=value['peak_RSS_bytes'])))
