"""Append-only exact interval intersection repair; retry failed ranks2/4 only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import struct
import time

HERE=Path(__file__).parent.resolve()
STEM='sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-'
started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


old_path=HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v4.py'
new_path=HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v5.py'
assert sha(old_path)=='00ff16394ebea62521849e09d0e3120e48dbba4e14df51d647312e0ff328ddba'
old=old_path.read_text();tree=ast.parse(old)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='intersection')
before=ast.get_source_segment(old,node)
after='''def intersection(a,b):
    left,right=merged(a),merged(b);i=j=0;overlap=[]
    while i<len(left) and j<len(right):
        x,y=left[i];u,v=right[j];start,stop=max(x,u),min(y,v)
        if start<stop:overlap.append((start,stop))
        if y<=v:i+=1
        else:j+=1
    return causal.intervals_union(overlap)'''
routes=[(before,after),('readout-preparation-v4.json','readout-preparation-v5.json'),
    ('readout-admitted-plan-v4.json','readout-admitted-plan-v5.json'),
    ("f'rank{a.rank}-result-v4.json'","f'rank{a.rank}-result-v5.json'")]
new=old
for a,b in routes:assert new.count(a)==1;new=new.replace(a,b,1)
recovered=new
for a,b in reversed(routes):recovered=recovered.replace(b,a,1)
assert recovered==old;ast.parse(new)
if new_path.exists():assert new_path.read_text()==new
else:
    with new_path.open('x') as stream:stream.write(new)
causal_path=HERE/'e2b_sft_critical_path_profile_readout_v3_resume_20261008.py'
causal=causal_path.read_text()
union_source_path=HERE/'e2b_pointer_profile_readout_v2_resume_20261008.py'
causal=union_source_path.read_text()
union=next(n for n in ast.parse(causal).body if isinstance(n,ast.FunctionDef) and n.name=='intervals_union')
merged=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='merged')
namespace={}
exec(compile(ast.Module(body=[union,merged],type_ignores=[]),'original-interval-union-and-merge','exec'),namespace)
class Union:pass
union_object=Union();union_object.intervals_union=namespace['intervals_union'];namespace['causal']=union_object
exec(before,namespace);prior=namespace['intersection'];exec(after,namespace);fixed=namespace['intersection']
edge=[([],[]),([],[(0.,1.)]),([(0.,1.)],[(1.,2.)]),([(0.,2.)],[(.5,1.),(1.,1.5)]),
    ([(3.,4.),(0.,2.),(1.,1.),(0.,2.)],[(.25,3.5)]),([(-0.,0.),(0.,2.)],[(-1.,-0.),(0.,1.)]),
    ([(1e12,1e12+.000244140625)],[(1e12+.0001220703125,1e12+.00048828125)])]
generator=random.Random(7)
for _ in range(64):
    pair=[]
    for side in range(2):
        intervals=[]
        for _ in range(generator.randrange(40)):
            a=generator.randrange(-400,400)/8;b=a+generator.randrange(40)/8;intervals.append((a,b))
        generator.shuffle(intervals);pair.append(intervals)
    edge.append(tuple(pair))
for a,b in edge:
    first,second=prior(a,b),fixed(a,b)
    assert struct.pack('>d',first)==struct.pack('>d',second)
proof_path=HERE/(STEM+'readout-source-proof-v5.json')
old_proof=HERE/(STEM+'readout-source-proof-v4.json')
proof={'status':'EXACT_INTERVAL_UNION_SOURCE_INVERSE_AND_FIXTURES_PASS','old_reader':{'path':str(old_path),'sha256':sha(old_path)},
    'new_reader':{'path':str(new_path),'sha256':sha(new_path)},'exact_inverse':True,'routes':[{'old':a,'new':b} for a,b in routes],
    'finite_endpoint_cases':len(edge),'result_double_bits_equal_all_cases':True,'same_original_merged_and_intervals_union_used':True,
    'algorithm':'Sort/merge unchanged; intersect disjoint merged lists with two pointers, at mostlen(left)+len(right)-1 iterations. Same max/min endpoints, positive-width rule and original final intervals_union; no tolerance change.',
    'interval_union_provider':{'path':str(union_source_path),'sha256':sha(union_source_path)},
    'failed_CPU_preparation_preserved':{str(HERE/'sft31_host_layout_critical_profile_resume_20261009_CPU_prepare_v5.py'):sha(HERE/'sft31_host_layout_critical_profile_resume_20261009_CPU_prepare_v5.py'),str(HERE/(STEM+'CPU-preparation-receipt-v5.json')):sha(HERE/(STEM+'CPU-preparation-receipt-v5.json'))},
    'v4_cap_proof_reused':{'path':str(old_proof),'sha256':sha(old_proof)},
    'call_count_schema_evidence':{'actual_calls_per_rank':8078,'decomposition':{'Linear':3302,'native._native_forward':1980,'native._native_prepared':1980,'native._cpu_input_layout':452,'FSDPGemma4TextDecoderLayer':120,'Gemma4TextAttention':120,'RecomputedMLP':120,'Gemma4TextRotaryEmbedding':2,'Gemma4TextModel':1,'Gemma4TextScaledWordEmbedding':1},
        'meaning':'Nested annotated calls across forward and checkpoint replay, not count of model modules. Exact60distinctMLPs each observedtwice.8078<original31Bproducer16384; unchanged oldE2B4096 belongs to separate smaller producer.',
        'original_E2B_cap_unchanged':True},
    'unchanged_gates':'Strict95/verified-flow95, scalar source labels, all state/cache/lease/archive/source gates and110worker/120queue seconds.',
    'scope':'Metadata/source proof only; no trace read, no causal profile, no framework/GPU call',
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started}}
assert sum(proof['call_count_schema_evidence']['decomposition'].values())==8078
write(proof_path,proof)
old_prep=HERE/(STEM+'readout-preparation-v4.json');prep=read(old_prep)
prep.update(schema='held_complete_update_profile_CPU_readout_v5',maximum_CPU_readout_cost_seconds=240,
    phase_order='ReuseGPUC0/CPUqualC0 and successfulv4ranks0/1/3/5 unchanged; retry only failed ranks2/4 with exact linear intersection.',
    reader={'path':str(new_path),'sha256':sha(new_path)})
for rank in (2,4):prep['rank_outputs'][rank]=str(HERE/(STEM+f'rank{rank}-result-v5.json'))
prep['source_sha256']={**prep['source_sha256'],str(old_prep):sha(old_prep),str(old_path):sha(old_path),
    str(new_path):sha(new_path),str(proof_path):sha(proof_path),str(Path(__file__).resolve()):sha(__file__)}
prep_path=HERE/(STEM+'readout-preparation-v5.json');write(prep_path,prep)
manifests=[]
for rank in (2,4):
    mf=read(HERE/(STEM+f'rank{rank}-readout-manifest-v4.json'));cmd=mf['command'];cmd[1]=str(new_path)
    cmd[cmd.index('--plan')+1]=str(HERE/(STEM+'readout-admitted-plan-v5.json'));cmd[cmd.index('--output')+1]=prep['rank_outputs'][rank]
    mf.update(label=f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261009_v5',
        hold_reason='Freshroot admission; only previouslyfailedrank2/4; successfulv4ranksneverreparsed',source_sha256={**prep['source_sha256'],str(prep_path):sha(prep_path)})
    path=HERE/(STEM+f'rank{rank}-readout-manifest-v5.json');write(path,mf);manifests.append({'path':str(path),'sha256':sha(path)})
ready={'status':'HELD_ONLY_RANK2_4_LINEAR_INTERVAL_RETRY','reader':prep['reader'],'preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'proof':{'path':str(proof_path),'sha256':sha(proof_path)},'manifests':manifests,'rank_outputs':prep['rank_outputs'],
    'resources':prep['resources'],'total_queue_cost_seconds':240,'original_GPU_and_qualification_unchanged':True,
    'root_binding':'Same exactv4AP/MFformula, substituting newv5CPUprep/reader/output identities only; root source union retains oldv4failure evidence separately. No new GPU plan/operation.',
    'CPU_source_preparation':proof['CPU']}
path=HERE/(STEM+'readout-ready-v5.json');write(path,ready)
print(json.dumps({'ready':str(path),'SHA':sha(path),'reader_SHA':sha(new_path),'preparation_SHA':sha(prep_path),'proof_SHA':sha(proof_path),'CPU':proof['CPU']}))
