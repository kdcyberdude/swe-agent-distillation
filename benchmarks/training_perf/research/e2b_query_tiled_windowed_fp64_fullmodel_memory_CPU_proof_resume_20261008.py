"""CPU source/resource/earned-record and fail-closed qualification proof; no model/GPU."""
import argparse
import ast
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from unittest.mock import patch
import e2b_query_tiled_windowed_fp64_fullmodel_memory_resume_20261008 as w
import e2b_query_tiled_windowed_fp64_fullmodel_memory_readout_resume_20261008 as r

HERE=Path(__file__).resolve().parent

def run():
    began=time.monotonic();checks=[]
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Memory proof110s')))
    signal.setitimer(signal.ITIMER_REAL,110)
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    for module in (w,r):
        out=io.StringIO()
        with patch.object(sys,'argv',[module.__file__]),redirect_stdout(out):module.main()
        check(module.__name__+' defaultoff before framework','false' in out.getvalue() and 'torch' not in sys.modules)
    oldraw=Path(w.original.__file__).read_text()
    for name in ('admit','run'):
        original=ast.get_source_segment(oldraw,next(n for n in ast.parse(oldraw).body if isinstance(n,ast.FunctionDef) and n.name==name))
        code=w.source(name)
        if name=='admit':code=w.operation.replace(code,'    qualification(plan)\n','')
        if name=='run':
            code=w.operation.replace(code,"\n                  'qualified_generated_operation': plan['qualified_operation'],",'')
        for old,new in [
            ("'e2b_query_tiled_attention_resume_20261008.py'","'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'"),
            ('import e2b_query_tiled_attention_resume_20261008 as tiled','import e2b_query_tiled_attention_windowed_fp64_resume_20261008 as tiled'),
            ("'Fullmodel memory110s'","'Windowed F64 fullmodel memory170s'"),
            ('time.monotonic() - began <= 110','time.monotonic() - began <= 170'),
            ("'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1'","'e2b_windowed_fp64_fullmodel_retained13187_memory_screen_v1'"),
            ("'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'","'ACTUAL_13187_WINDOWED_F64_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'"),
            ("'fullmodel-memory-screen.json'","'windowed-fp64-fullmodel-memory-screen.json'")]:
            code=code.replace(new,old)
        check('Original memory '+name+' exact declared kernel/qualification/cost/metadata seams',code==original)
        compile(w.source(name),'<memory-source>','exec')
    # Prove actual original admission still enforces all earned13187 input/authority/initial-state checks.
    oldprep=HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-preparation-v1.json'
    plan=json.loads(oldprep.read_text());plan.update(dispatch_allowed=True,default_off=False,policy=w.POLICY,kernel_sha256=w.sha(w.KERNEL))
    entered=[]
    scope={**vars(w.original),'__file__':str(w.WORKER),'POLICY':w.POLICY,'qualification':lambda p:entered.append(p)}
    exec(compile(w.source('admit'),'<actual-original-admission-new-kernel>','exec'),scope)
    check('Actual retained record/authority/adapter/checkpoint/source admission unchanged',
          scope['admit'](plan,{'CUDA_VISIBLE_DEVICES':w.UUID},{45}) is None and entered==[plan])
    for name,changed in [('policy cost',{'policy':w.original.POLICY}),('held',{'dispatch_allowed':False}),
        ('GPU',{'physical_GPU':1}),('kernel',{'kernel_sha256':'0'*64}),('fake reward',{'partial_group_rewards':[1]*6}),
        ('update claim',{'genuine_GRPO_update_or_quality_claim':True})]:
        reject('Actual original memory admission rejects '+name,
            lambda changed=changed:scope['admit']({**plan,**changed},{'CUDA_VISIBLE_DEVICES':w.UUID},{45}))
    required={'result_path':str(w.QUALIFIED_RESULT),'reader_path':str(w.READER),'reader_sha256':w.sha(w.READER),
        'worker_path':str(w.operation.WORKER),'worker_sha256':w.sha(w.operation.WORKER),'kernel_sha256':w.sha(w.KERNEL),
        'status':'RETAINED_CASES_WINDOWED_F64_TILED_ACCURACY_CONTROL_PASS',
        'all_original_generated_operation_accuracy_gates_pass':True}
    reject('Future qualification cannot substitute null planned result',
           lambda:w.qualification({'required_operation_qualification':required,'qualified_operation':None}))
    with tempfile.TemporaryDirectory(prefix='synthetic-windowed-memory-qualification-') as raw:
        tmp=Path(raw);result=tmp/'synthetic-qualified-result.json'
        gp=tmp/'synthetic-plan.json';gp.write_text(json.dumps({'kernel_sha256':w.sha(w.KERNEL),
            'worker_sha256':w.sha(w.operation.WORKER),'cases':w.operation.CASES,'policy':w.operation.POLICY}))
        pp=tmp/'synthetic-prep.json';pp.write_text('{}');mf=tmp/'synthetic-mf.json';mf.write_text('{}')
        job=tmp/'synthetic-job';job.mkdir();receipt=job/'receipt.json'
        receipt.write_text(json.dumps({'exit_code':0,'reason':'completed','timed_out':False,'resource_violation':None}))
        link=lambda p:{'path':str(p),'sha256':w.sha(p)}
        verdict={'schema':'e2b_query_tiled_attention_windowed_fp64_independent_readout_v1','status':required['status'],
            'all_original_generated_operation_accuracy_gates_pass':True,'policy':w.operation.POLICY,
            'cases':[{'all_candidate_original_accuracy_gates_pass':True} for _ in range(4)],
            'original_failures_reinterpreted_or_budgets_relaxed':False,'actual_model13187_numerically_qualified':False,
            'automatic_promotion':False,'operation':{'preparation':link(pp),'admitted_plan':link(gp),'manifest':link(mf),'job':str(job)}}
        result.write_text(json.dumps(verdict))
        with patch.object(w,'QUALIFIED_RESULT',result):
            req={**required,'result_path':str(result)}
            qplan={'required_operation_qualification':req,'qualified_operation':link(result)}
            check('Synthetic earned-style exact pinned PASS qualification boundary',w.qualification(qplan) is None)
            for field,value in [('status','FAIL'),('all_original_generated_operation_accuracy_gates_pass',False),
                ('actual_model13187_numerically_qualified',True),('automatic_promotion',True),
                ('original_failures_reinterpreted_or_budgets_relaxed',True),('cases',[])]:
                changed={**verdict,field:value};result.write_text(json.dumps(changed))
                reject('Qualification rejects '+field,lambda:w.qualification({**qplan,'qualified_operation':link(result)}))
            result.write_text(json.dumps(verdict))
            bad={**qplan,'qualified_operation':{'path':str(result),'sha256':'0'*64}}
            reject('Qualification result identity changed',lambda:w.qualification(bad))
            receipt.write_text(json.dumps({'exit_code':1,'reason':'failed','timed_out':False,'resource_violation':None}))
            reject('Qualification original GPU receipt failure',lambda:w.qualification(qplan))
    # Exact old independently-qualified full-memory source apart from declared routes/cost/F64 witness.
    code=r.source()
    insertion="        window_ledger(row)\n    worker.qualification(plan)\n    require(result['qualified_generated_operation']==plan['qualified_operation'], 'Executed new operation qualification binding')\n"
    code=w.operation.replace(code,insertion,'')
    seams=[
        ("'preparation-v1.json'","'preparation-v2.json'"),
        ("'worker/fullmodel-memory-screen.json'","'worker/windowed-fp64-fullmodel-memory-screen.json'"),
        ("receipt['wall_seconds'] <= 120","receipt['wall_seconds'] <= 180"),
        ("manifest['timeout_seconds'] == 120","manifest['timeout_seconds'] == 180"),
        ("result['worker_seconds'] <= 110","result['worker_seconds'] <= 170"),
        ("'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1'","'e2b_windowed_fp64_fullmodel_retained13187_memory_screen_v1'"),
        ("'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'","'ACTUAL_13187_WINDOWED_F64_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'"),
        ("'F32_shared_casts_outside_tiles'","'F64_shared_casts_outside_tiles'"),
        ("'root_actual13187_query_tiled_fullmodel_memory_readout_v1'","'root_actual13187_windowed_fp64_fullmodel_memory_readout_v1'"),
        ("'ACTUAL_13187_QUERY_TILED_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED'","'ACTUAL_13187_WINDOWED_F64_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED'")]
    for old,new in seams:code=w.operation.replace(code,new,old)
    raw=Path(r.original.__file__).read_text()
    old=ast.get_source_segment(raw,next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='assess'))
    check('Independent memory resource/archive/100VJP70layer/restore/nonpromotion formulas unchanged',code==old)
    compile(r.source(),'<independent-memory-reader>','exec')
    for window,dim in ((512,256),(None,512)):
        row={'sliding_window':window,'head_dim':dim,
            'tile_query_and_key_ranges':[[s,min(s+512,13187),max(0,s-511) if window else 0,
                min(s+512,13187) if window else 13187] for s in range(0,13187,512)],
            'supplied_mask_sliced_not_replaced':True,'global_full_key_set_unchanged':window is None,
            'mask_witness':{'full_canonical_mask_verified':True,'mask_identity_cache_hit':False,
                'new_mask_elements_checked':13187**2,'mask_tensor_version':0},
            'zero_weight_domain':{'Q_abs_max':8.,'K_abs_max':4.,'V_finite':True,'declared_QK_abs_max':65536.,
                'conservative_F64_score_abs_bound':2*dim*65536.**2,'mask_minimum':-3.3895313892515355e38,
                'masked_minus_rowmax_upper_bound':-3.3895313892515355e38+4*dim*65536.**2,
                'F64_exp_exact_zero_below':-800.,'removed_probabilities_exact_zero_under_declared_domain':True}}
        check('Actual13187 synthetic '+str(window)+' full-range/domain ledger',r.window_ledger(row) is None)
        for field,value in [('tile_query_and_key_ranges',[]),('supplied_mask_sliced_not_replaced',False),
            ('global_full_key_set_unchanged',window is not None)]:
            reject('Ledger rejects '+str(window)+' '+field,lambda field=field,value=value:r.window_ledger({**row,field:value}))
        bad=copy.deepcopy(row);bad['zero_weight_domain']['Q_abs_max']=float('nan')
        reject('Ledger rejects nonfinite magnitude',lambda:r.window_ledger(bad))
        bad=copy.deepcopy(row);bad['zero_weight_domain']['removed_probabilities_exact_zero_under_declared_domain']=False
        reject('Ledger rejects missing exact-zero proof',lambda:r.window_ledger(bad))
    check('No framework import or GPU/HTTP/Docker/model construction','torch' not in sys.modules)
    result={'schema':'e2b_windowed_fp64_fullmodel_memory_CPU_source_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'worker_sha256':w.sha(w.__file__),'reader_sha256':r.sha(r.__file__),'kernel_sha256':w.sha(w.KERNEL),
        'proof_source_sha256':r.sha(__file__),'original_worker_sha256':w.ORIGINAL_SHA,'original_reader_sha256':r.ORIGINAL_SHA,
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'math_threads':1,'GPU_framework_calls':0},
        'scope':'Actual retained original record/source/adapter/checkpoint admission reused; only future numerical qualification boundary stubbed there. Separate temporary synthetic qualification/ledger guards and exact inverse source proofs. No new GPU result, fullmodel13187 numerical or learner promotion.'}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    signal.setitimer(signal.ITIMER_REAL,0);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
