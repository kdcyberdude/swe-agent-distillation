"""Small stdlib physical fixtures and forty-component metadata only."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import importlib.machinery
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import tempfile
import time
from contextlib import redirect_stdout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-first-local-array-readout-prep-resume-20261011-'
READ = Path.read_bytes
cache = {}; source_bytes = 0

def require(ok, message):
    if not ok: raise ValueError(message)

def read(path):
    global source_bytes
    path = Path(path).resolve()
    require('/benchmarks/results/' not in str(path) and path.suffix in ('.py','.md','.json'), 'Source/retained source metadata only')
    st = path.stat(); ident = (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    require(st.st_size <= 2*2**20, 'Bounded source file')
    if str(path) in cache:
        require(cache[str(path)][0] == ident, 'Source cache unchanged'); return cache[str(path)][1]
    require(source_bytes+st.st_size <= 64*2**20, '64MiB source budget')
    raw = READ(path); source_bytes += len(raw); cache[str(path)] = (ident,raw); return raw

def load(path,name):
    namespace = {'__name__':name,'__file__':str(path)}
    exec(compile(read(path),str(path),'exec'),namespace)
    return namespace

def rejected(callback):
    try: callback()
    except (ValueError,KeyError,AssertionError,TypeError,json.JSONDecodeError): return
    raise AssertionError('Invalid fixture accepted')

def records_fixture(reader,prep,actives=None):
    records = {}; actives = actives or {a:'/RAM/'+a+'/worker/candidate' for a in ('control','candidate')}
    ordered = []
    def item(module,ordinal,kind,rank):
        shape = reader['component_shape'](module,ordinal,kind)
        return dict(name=reader['key'](module,ordinal,kind),module=module,component=kind,
            chunk_ordinal=ordinal,capture_ordinal=0,shape=shape,stride=list(range(len(shape))),
            clone_stride=list(range(len(shape))),dtype='torch.bfloat16',device='cuda:'+str(rank),
            bytes=2*math.prod(shape),source_data_ptr=100,clone_data_ptr=200,source_storage_offset=0,
            source_version=0,source_phase='immediate_native_expand_output_VJP' if kind=='G_B' else 'original_forward',
            original_arithmetic_unchanged=True,input_gradient_returned_unchanged=kind=='G_B')
    for module in reader['TARGETS']:
        ordered += [(module,0,k) for k in ('X',)] + [(module,None,k) for k in ('A','B')]
        ordered += [(module,0,k) for k in ('Z','base_output')] + [(module,1,k) for k in ('X','Z','base_output')]
    ordered += [(module,ordinal,'G_B') for module in reversed(reader['TARGETS']) for ordinal in (1,0)]
    for arm in ('control','candidate'):
        records[arm] = []
        for rank in range(6):
            selected = rank == (4 if arm=='control' else 5)
            tensors = [item(*v,rank) for v in ordered] if selected else []
            for i,t in enumerate(tensors): t['capture_ordinal'] = i
            total = sum(t['bytes'] for t in tensors)
            payload = dict(path=actives[arm]+f'/rank{rank}.first-local.safetensors',
                bytes=total+4096,sha256='a'*64) if selected else None
            row = dict(schema='sft31_first_local_divergence_capture_v1',arm=arm,rank=rank,selected=selected,
                original_example=(prep['original_corpus']['batches'][0]['per_rank'][rank] if arm=='control'
                    else reader['selected'](prep['policy'],rank)),original_corpus_batch=prep['original_corpus']['batches'][0],
                target_original_example_index=4,marker=[1,0,prep['original_corpus']['batches'][0]['sha256'],
                    hashlib.sha256(str(rank).encode()).hexdigest(),prep['original_corpus']['batches'][0]['global_target_tokens']],
                original_phase_order=prep['capture_contract']['original_phase_order'],actual_productive_updates=1,
                trainable_parameter_count=220,parameter_names=['native_parameter_'+str(i) for i in range(220)],
                tensors=tensors,captured_tensor_bytes=total,payload=payload,
                GPU_clones_retained_through_quiescence_and_successful_export=True,productive_CPU_staging=False,
                export_after_original_Adam_and_final_sync=True,first_forward_chunk_context_inverse=True,
                checkpoint_replay_captured=False,qv_source_sha256=prep['capture_contract']['qv_source_sha256'],
                native_BF16_LoRA_source_sha256=prep['capture_contract']['native_BF16_LoRA_source_sha256'],
                operation_acceptance_threshold=None,whole_gradient_threshold=None)
            row.update({k:False for k in ('numerical_qualified','finite_qualified','performance_qualified','fit_qualified',
                'pilot_quality_qualified','training_quality_qualified')})
            records[arm].append(row)
    return records,actives

def metadata_controls(reader,prep):
    records,actives = records_fixture(reader,prep)
    result = reader['align'](records,prep,actives)
    require(result['paired_component_count'] == 40 and result['selected_records']['control']['captured_tensor_bytes'] == 233280256
        and result['qualification'] == reader['HOLDS'] and not result['arrays_inspected'], 'Exact forty-component metadata alignment')
    probes = [lambda r:r['candidate'][5]['marker'].__setitem__(3,'f'*64),
        lambda r:r['candidate'][5]['original_example'].update(original_example_index=3),
        lambda r:r['candidate'][5]['original_example'].update(input_ids_sha256='0'*64),
        lambda r:r['control'][4]['original_example'].update(repo='foreign'),
        lambda r:r['candidate'][5]['tensors'][0].update(shape=[True,1024,5376]),
        lambda r:r['candidate'][5]['tensors'][0].update(dtype='torch.float32'),
        lambda r:r['candidate'][5]['tensors'][0].update(capture_ordinal=3),
        lambda r:r['candidate'][5]['tensors'][0].update(source_data_ptr=200),
        lambda r:r['candidate'][5]['tensors'][-1].update(input_gradient_returned_unchanged=False),
        lambda r:r['candidate'][5]['tensors'].pop(),
        lambda r:r['candidate'][0].update(payload={'path':'foreign','bytes':1,'sha256':'a'*64}),
        lambda r:r['candidate'][5].update(qv_source_sha256='0'*64),
        lambda r:r['candidate'][5].update(fit_qualified=True),
        lambda r:r['candidate'][5].update(operation_acceptance_threshold=.1)]
    for probe in probes:
        bad = deepcopy(records); probe(bad); rejected(lambda:reader['align'](bad,prep,actives))
    return result,len(probes)

def admission_controls(reader,prep):
    records,actives=records_fixture(reader,prep,{a:prep['jobs_root']+'/'+prep['jobs'][a]+'/worker/candidate'
        for a in ('control','candidate')})
    files={};reads=[]
    def put(path,value):
        raw=json.dumps(value).encode();files[path]=raw
        return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    class RAMMeta:
        def read(self,ref):
            reads.append(ref['path'])
            if ref['path'] in files:
                raw=files[ref['path']]
                require(len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256'],'Exact serialized RAM metadata pin')
                return json.loads(raw)
            raw=read(ref['path'])
            require(len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256'],'Exact retained source-metadata pin')
            return json.loads(raw)
    capture=json.loads(read(prep['capture_preparation']['path']))
    release=put('/RAM/released.json',dict(schema='sft31_numerical_capture_pair_released_leases_v1',passed=True,
        GPUs=list(range(6)),GPU_UUIDs=prep['GPU_UUIDs'],leases_released=True,no_running_or_pending_GPU_jobs=True))
    permit=dict(released_leases=release,arms={})
    for arm in ('control','candidate'):
        job=prep['jobs_root']+'/'+prep['jobs'][arm];active=actives[arm]
        base=json.loads(read(capture['arms'][arm]['AP']['path']))
        ap=deepcopy(base);ap.update(schema='sft31_root_admitted_numerical_capture_v1',job_label=prep['jobs'][arm],
            numerical_capture=dict(contract=prep['capture_contract']))
        ar=put('/RAM/'+arm+'-AP.json',ap)
        mf=dict(label=prep['jobs'][arm],gpus=list(range(6)),diagnostic_timing=True,
            command=['/exact/interpreter','/exact/immutable/controller','--output','{output}'])
        mr=put('/RAM/'+arm+'-MF.json',mf)
        c0=put(job+'/receipt.json',dict(label=prep['jobs'][arm],exit_code=0,reason='completed',gpus=list(range(6)),
            command=[v.replace('{output}',job+'/worker') for v in mf['command']]))
        admission=put('/RAM/'+arm+'-source-admission.json',dict(schema='sft31_root_numerical_capture_actual_admission_v1',
            passed=True,arm=arm,AP=ar,MF=mr,qualification=dict(numerical=False,finite=False,pilot_quality=False,
                training_quality=False,performance=False,fit=False,gain=False)))
        closure=put(active+'/all-rank-first-local-capture-closure.json',dict(passed=True,arm=arm,actual_productive_updates=1,
            target_original_example_index=4,selected_rank=4 if arm=='control' else 5,operand_components=40,
            native_producer_payload_SHA_retained=True,independent_payload_SHA=False,payload_bytes=records[arm][4 if arm=='control' else 5]['payload']['bytes'],
            numerical_qualified=False,finite_qualified=False,fit_qualified=False,performance_qualified=False,
            pilot_quality_qualified=False,complete_cycle_qualified=False,operation_acceptance_threshold=None))
        permit['arms'][arm]=dict(AP=ar,MF=mr,C0=c0,actual_source_admission=admission,capture_closure=closure,
            capture_metadata=[put(active+f'/rank{r}.first-local.json',row) for r,row in enumerate(records[arm])])
    result=reader['metadata_admission'](permit,prep,RAMMeta())
    require(result['metadata_alignment_passed'] and result['payload_bytes_read']==0
        and result['actual_evidence']['control']['C0']==permit['arms']['control']['C0'],'Actual metadata admission positive')
    targets=[('C0',lambda v:v.update(exit_code=1)),('C0',lambda v:v['command'].__setitem__(-1,'{output}')),
        ('AP',lambda v:v['original_corpus']['batches'][0].update(global_target_tokens=1)),
        ('actual_source_admission',lambda v:v['qualification'].update(numerical=True)),
        ('capture_closure',lambda v:v.update(independent_payload_SHA=True))]
    for field,probe in targets:
        bad=deepcopy(permit);ref=bad['arms']['candidate'][field];value=json.loads(files[ref['path']]);probe(value)
        prior=files[ref['path']]
        bad['arms']['candidate'][field]=put(ref['path'],value)
        try:rejected(lambda:reader['metadata_admission'](bad,prep,RAMMeta()))
        finally:files[ref['path']]=prior
    require(not any(path.endswith('.safetensors') for path in reads),'Metadata admission never reads/stats operand payloads')
    return len(targets)

def header_controls(reader):
    metadata = dict(tensors=[dict(name='X',shape=[1,2],dtype='torch.bfloat16',bytes=4),
                             dict(name='G_B',shape=[1,2],dtype='torch.bfloat16',bytes=4)])
    header = {'X':dict(dtype='BF16',shape=[1,2],data_offsets=[0,4]),
              'G_B':dict(dtype='BF16',shape=[1,2],data_offsets=[4,8])}
    def packed(h,body=b'\0'*8):
        raw = json.dumps(h).encode(); return struct.pack('<Q',len(raw))+raw+body
    good = packed(header); parsed,start = reader['decode'](good,metadata)
    require(parsed == header and start+8 == len(good), 'Actual strict physical decoder positive')
    probes = [lambda h:h['X'].update(dtype='F32'),lambda h:h['X'].update(shape=[True,2]),
        lambda h:h['X'].update(shape=[1,-2]),lambda h:h['X'].update(data_offsets=[False,4]),
        lambda h:h['G_B'].update(data_offsets=[2,6]),lambda h:h['G_B'].update(data_offsets=[5,9]),
        lambda h:h['G_B'].update(data_offsets=[4,10]),lambda h:h.update(foreign=h.pop('X'))]
    for probe in probes:
        bad = deepcopy(header); probe(bad); rejected(lambda:reader['decode'](packed(bad),metadata))
    rejected(lambda:reader['decode'](good[:-1],metadata)); rejected(lambda:reader['decode'](good+b'x',metadata))
    rejected(lambda:reader['decode'](struct.pack('>Q',len(json.dumps(header).encode()))+good[8:],metadata))
    duplicate = b'{"X":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},"X":{}}'
    rejected(lambda:reader['decode'](struct.pack('<Q',len(duplicate))+duplicate+b'\0'*8,metadata))
    values = [struct.unpack('<f',struct.pack('<I',b<<16))[0]
              for b in (0,0x8000,0x3f80,0xbf80,1,0x7f7f,0x7f80,0xff80,0x7fc0)]
    require(values[:4] == [0.,-0.,1.,-1.] and math.copysign(1,values[1]) == -1
        and values[4] == 2**-133 and math.isfinite(values[5]) and values[6] == math.inf
        and values[7] == -math.inf and math.isnan(values[8]), 'Little-endian IEEE BF16 scalar fixture')
    a,b = values[5],values[4]
    require(b*.5-0.*.5 != 0 and a*.5-a*.5 == 0, 'Tiny change survives an unchanged BF16 maximum')
    return 12

def io_controls(reader):
    with tempfile.TemporaryDirectory(prefix='sft31-first-local-readout-proof-') as directory:
        path = Path(directory)/'tiny.safetensors'; path.write_bytes(b'tiny synthetic bytes')
        ref = dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        require(reader['pinned'](ref,'.safetensors',1024) == b'tiny synthetic bytes','Actual bounded FD/path/SHA single read')
        bad = dict(ref,bytes=2048); rejected(lambda:reader['pinned'](bad,'.safetensors',1024))
        other = Path(directory)/'alias.safetensors'; os.link(path,other)
        aligned = dict(producer_payload_refs={'control':ref,'candidate':dict(ref,path=str(other))},paired_component_count=40,
            thresholds=dict(operation_acceptance=None,whole_gradient=None,significant_outlier=None),qualification=reader['HOLDS'],
            same_input_reference_available=False,selected_records={'control':dict(payload=ref),
                'candidate':dict(payload=dict(ref,path=str(other)))})
        rejected(lambda:reader['payload_preflight'](aligned))
        other.unlink(); other.symlink_to(path); rejected(lambda:reader['payload_preflight'](aligned))
    return 3

def main_preflight(reader,prep,alignment,source):
    class StopPayloadPhase(Exception): pass
    files = {}; hits = []
    def put(path,value):
        raw = json.dumps(value).encode(); files[path] = value
        return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    prep_ref = put(str(reader['PREP']),prep)
    source_sha = hashlib.sha256(source).hexdigest()
    alignment = deepcopy(alignment); alignment.update(reader_sha256=source_sha,preparation=prep_ref)
    align_ref = put('/RAM/closed-alignment.json',alignment)
    review_ref = put('/RAM/review.json',dict(passed=True,reader_sha256=source_sha,payload_bytes_read=0))
    cost_ref = put('/RAM/cost.json',dict(approved=True,limits=reader['LIMITS'],payload_read_authorized=True))
    permit = dict(schema='sft31_first_local_array_root_permit_v1',approved=True,limits=reader['LIMITS'],
        reader_sha256=source_sha,payload_read_authorized=True,numerical_qualification_authorized=False,
        independent_source_review=review_ref,preparation=prep_ref,cost=cost_ref,metadata_alignment=align_ref)
    class RAMPath:
        def __init__(self,path): self.path=str(path)
        def __str__(self): return self.path
        def is_absolute(self): return self.path.startswith('/')
        def resolve(self): return self
        def __eq__(self,other): return str(self)==str(other)
        def is_symlink(self): return False
        def exists(self): return False
        def stat(self): return type('Stat',(),dict(st_size=len(json.dumps(files[self.path]).encode())))()
        def read_bytes(self): require(self.path==str(reader['ENTRY']),'Only exact reader source'); return source
    class RAMMetadata:
        bytes=0
        def read(self,ref):
            raw = json.dumps(files[ref['path']]).encode(); require(hashlib.sha256(raw).hexdigest()==ref['sha256'],'Exact serialized RAM pins')
            self.bytes += len(raw); return deepcopy(files[ref['path']])
    saved = {k:reader[k] for k in ('Path','Metadata','arrays','os','resource','signal')}; argv=sys.argv
    def stop(value):
        hits.append(value); raise StopPayloadPhase()
    reader.update(Path=RAMPath,Metadata=RAMMetadata,arrays=stop,
        os=type('OS',(),dict(sched_getaffinity=lambda _: {46},environ=os.environ)),
        resource=type('Resource',(),dict(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda *_:None)),
        signal=type('Signal',(),dict(alarm=lambda *_:None)))
    try:
        for mode in ('valid','unapproved','promotion','wrong-cost','wrong-alignment'):
            item=deepcopy(permit)
            if mode=='unapproved': item['approved']=False
            if mode=='promotion': item['numerical_qualification_authorized']=True
            if mode=='wrong-cost': item['limits']=dict(reader['LIMITS'],payload_bytes_max=1)
            if mode=='wrong-alignment': item['metadata_alignment']=put('/RAM/bad-alignment.json',dict(alignment,arrays_inspected=True))
            ref=put('/RAM/permit.json',item); hits.clear()
            sys.argv=['reader','--run','--permit',ref['path'],'--permit-sha256',ref['sha256'],'--output','/RAM/new.json']
            if mode=='valid':
                try:reader['main']()
                except StopPayloadPhase:pass
                require(len(hits)==1,'Physical actual main reaches only separately admitted payload phase')
            else:
                rejected(reader['main']);require(not hits,'Invalid permit stops before payload phase')
    finally: reader.update(saved);sys.argv=argv
    return 4

def main():
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),
        'CPU44/math1/empty CUDA source proof')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.alarm(120); began=time.monotonic()
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/first-local-array-source-only-20261011'
    Path.read_bytes=lambda path:read(path) if str(path).startswith(str(ROOT)) else READ(path)
    original_data=importlib.machinery.SourceFileLoader.get_data
    def source_data(loader,path):
        if str(path).startswith(str(HERE)):
            require(str(path).endswith('.py'),'Source bytes rather than ambient pyc');return read(path)
        return original_data(loader,path)
    importlib.machinery.SourceFileLoader.get_data=source_data
    allowed=str(HERE/(PREFIX+'proof-v1.json'))
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path,mode=os.fsdecode(args[0]),args[1]
            temporary=path.startswith('/tmp/sft31-first-local-readout-proof-')
            if isinstance(mode,str) and any(c in mode for c in 'wax+'):
                require(path==allowed or temporary,'Only own proof or declared tiny temporary writes')
            elif path.startswith(str(ROOT)):
                require('/benchmarks/results/' not in path and Path(path).suffix in ('.py','.md','.json'),
                        'No actual job/header/payload/archive/model reads')
    sys.addaudithook(audit)
    reader=load(HERE/(PREFIX+'reader-v1.py'),'first_local_reader_source_fixture')
    prepare=load(HERE/(PREFIX+'prepare-v1.py'),'first_local_reader_prepare_fixture')
    # prepare's stdlib source loader is executed without writing .pyc.
    prep=prepare['build']()
    alignment,n=metadata_controls(reader,prep);n+=admission_controls(reader,prep)
    n+=header_controls(reader);n+=io_controls(reader)
    source=read(HERE/(PREFIX+'reader-v1.py'));n+=main_preflight(reader,prep,alignment,source)
    argv=sys.argv
    try:
        sys.argv=[str(HERE/(PREFIX+'reader-v1.py'))]
        with redirect_stdout(io.StringIO()) as output:
            exec(compile(source,str(HERE/(PREFIX+'reader-v1.py')),'exec'),
                {'__file__':str(HERE/(PREFIX+'reader-v1.py')),'__name__':'__main__'})
        require(json.loads(output.getvalue())['default_off'],'Physical sanitized default-off')
    finally:sys.argv=argv
    require(not set(sys.modules)&{'numpy','torch','triton','safetensors'},'No actual NumPy/GPU/framework imports')
    proof=dict(schema='sft31_first_local_array_source_proof_v1',passed=True,
        reader_sha256=hashlib.sha256(source).hexdigest(),gates=['Exact inherited physical BF16/scaled-FP32 functions',
            'Forty named source components; control4→candidate5 and all-six initial shard joins',
            'Actual metadata admission/C0 expanded command/source/math/producer/release guards with serialized RAM pins',
            'Physical tiny header/endian/nonfinite/tiny-coordinate controls',
            'Actual pinned FD/path/SHA and canonical physical alias controls',
            'Actual main phase gate and physical default-off'],negative_controls=n,
        source_metadata_bytes_read=source_bytes,elapsed_seconds=time.monotonic()-began,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,payload_bytes_read=0,
        actual_capture_metadata_bytes_read=0,actual_framework_GPU_calls=0,qualification=reader['HOLDS'],
        fixtures='Tiny synthetic bytes and serialized RAM metadata only; source-derived real40 shapes are not allocated. Actual main arrays collaborator stops after admission, before any actual payload.',
        inherited_numerical_fixture_reused='Frozen array-reader-review-proof-v1.py (05d0f1ed2bcacffad08efd8f8d67275e7a143400c26b14e5655183aeac4286d8); no repeated NumPy numerical proof',
        actual_readout_requires_separate_root_permit=True)
    with open(HERE/(PREFIX+'proof-v1.json'),'x') as handle:json.dump(proof,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(proof))

if __name__=='__main__':main()
