"""Tiny strict scalar metadata controls; never opens actual job metadata."""
import contextlib,copy,hashlib,io,json,runpy,statistics,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;P='grpo31-native-TP2-peer-runtime-readout-resume-20261011-'

def require(ok,msg):
    if not ok:raise AssertionError(msg)

def reject(call):
    try:call()
    except (ValueError,KeyError,TypeError):return
    raise AssertionError('Expected rejection')

def fixture(ns):
    rows=[]
    for rank in range(2):
        records=[]
        for dtype in ('torch.bfloat16','torch.float32'):
          for n in (1,2,1024):
            for arm in ('native','nccl_control')+(() if n==1024 else ('ipc_custom_control',)):
                backend='PYNCCL' if arm=='nccl_control' or n==1024 else 'CUSTOM';v=float(2 if arm=='nccl_control' else 1)*(rank+1)
                records.append(dict(dtype=dtype,shape=[n,5376],arm=arm,captured_backend=backend,eager_backends=[backend]*4,eager_epochs=4,graph_epochs=4,unequal_coordinates=0,producer_event_consumer_wait=True,stable_input_pointer=100+rank,stable_graph_output_pointer=200+rank,latency_gpu_event_ms=dict(eager=[v]*30,graph=[v/2]*30,warmup_repetitions=10,timed_repetitions=30,input_ready_before_start=True,numerical_check_after_end=True,CPU_tensor_operand_transport=False)))
        uuid=ns['PAIR'][rank];rows.append(dict(schema='grpo31_native_TP2_peer_latency_result_v1',passed=True,rank=rank,physical_GPU=rank,UUID=uuid,actual_device_uuid=dict(raw_type='torch._C._CUuuid',raw_bytes=list(ns['UUID'](uuid[4:]).bytes),normalized=uuid,raw_text=uuid[4:]),card='NVIDIA GeForce RTX 5090',capability=dict(access_supported=1,native_atomics_supported=0),records=records,retirement_after_device_and_peer_join=True,no_CPU_tensor_transport=True,diagnostic_only=True,timing_measured=True,actor_fit_numerical_quality_fullcycle_qualified=False,compiled_custom_kernel_primary_source_equivalence_earned=False,selected_optional_backend_binary_closure_earned=None,timing_scope='30 corresponding GPU event intervals per rank/mode; max of independent durations, no cross-device clock subtraction'))
    summary=[]
    for a,b in zip(rows[0]['records'],rows[1]['records']):
        s=dict(dtype=a['dtype'],shape=a['shape'],arm=a['arm'],eager_backend=a['eager_backends'][0],graph_backend=a['captured_backend'])
        for mode in ('eager','graph'):
            left=a['latency_gpu_event_ms'][mode];right=b['latency_gpu_event_ms'][mode];v=right[0]
            s[mode]=dict(rank0_gpu_event_ms=left,rank1_gpu_event_ms=right,corresponding_rank_max_ms=[v]*30,median_rank_max_ms=v,p95_rank_max_ms=v,mean_rank_max_ms=v,hypothetical_120_same_shape_row_collectives_ms=120*v)
        summary.append(s)
    for row in rows:row['rank_max_latency']=copy.deepcopy(summary)
    return rows

def check():
    start=time.monotonic();path=H/(P+'latency-reader-v1.py');ns=runpy.run_path(str(path),run_name='strict_scalar_fixture')
    require(ns['_inverse']==ns['_original'],'Exact retained native metadata closure inverse')
    rows=fixture(ns)
    for n,row in enumerate(rows):ns['cases'](row,n)
    summary=ns['timing_summary'](rows);comparison=ns['comparisons'](summary)
    require(len(comparison)==12 and all(v['PyNccl_over_native_median_ratio']==2 and v['native_hypothetical_120_ms']==120*v['native_rank_max_median_ms'] for v in comparison),'Known scalar rank-max/median/120 arithmetic')
    negative=0
    for kind in ('nan','inf','zero','int','bool','short','warmup','CPU','scope','backend','median','p95'):
        r=copy.deepcopy(rows);t=r[0]['records'][0]['latency_gpu_event_ms']
        if kind in ('nan','inf','zero','int','bool'):t['eager'][0]={'nan':float('nan'),'inf':float('inf'),'zero':0.0,'int':1,'bool':True}[kind]
        elif kind=='short':t['eager'].pop()
        elif kind=='warmup':t['warmup_repetitions']=9
        elif kind=='CPU':t['CPU_tensor_operand_transport']=True
        elif kind=='scope':r[1]['timing_scope']='cross GPU clock subtraction'
        elif kind=='backend':r[1]['records'][0]['captured_backend']='PYNCCL'
        elif kind=='median':r[0]['rank_max_latency'][0]['eager']['median_rank_max_ms']=1.0
        else:r[1]['rank_max_latency'][0]['graph']['p95_rank_max_ms']=2.0
        reject(lambda:ns['timing_summary'](r));negative+=1
    glob=ns['run'].__globals__;old_read=glob['read'];old_close=glob['_native_close'];calls=[]
    def failed(path):calls.append(str(path));return dict(label=ns['LABEL'],exit_code=1,reason='failure',timed_out=False)
    glob['read']=failed;glob['_native_close']=lambda:(_ for _ in ()).throw(AssertionError('Any actual metadata phase forbidden'))
    try:reject(ns['run'])
    finally:glob['read']=old_read;glob['_native_close']=old_close
    require(calls==[str(ns['J']/'receipt.json')],'C0 is the sole metadata lookup before failure')
    old=sys.argv;sys.argv=[str(path)];buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):runpy.run_path(str(path),run_name='__main__')
    finally:sys.argv=old
    require(buf.getvalue().strip()=='DEFAULT_OFF_TP2_LATENCY_METADATA_NO_ACTIONS','Physical defaultoff zero job reads')
    b=path.read_bytes()
    return dict(schema='TP2_latency_independent_reader_scalar_source_proof_v1',passed=True,gates=5,negative_controls=negative+1,reader=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()),source_inverse_seams=len(ns['_seams']),actual_job_reads=0,GPU_framework_payload_actions=0,wall_seconds=time.monotonic()-start)

if __name__=='__main__':
    out=check();path=H/(P+'latency-reader-proof-v1.json')
    with path.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(out))
