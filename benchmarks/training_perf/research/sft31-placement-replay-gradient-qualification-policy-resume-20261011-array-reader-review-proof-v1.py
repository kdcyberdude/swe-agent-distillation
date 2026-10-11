"""Tiny synthetic BF16 fixtures only; no retained gradient payloads."""
import ast
from contextlib import redirect_stdout
import hashlib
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
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-placement-replay-gradient-qualification-policy-resume-20261011-'
SOURCE = HERE / 'sft31-placement-replay-gradient-array-root-resume-20261011-reader-v1.py'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main_preflight(namespace, raw_source):
    """Real main, RAM file overlay; stop at first synthetic payload read."""
    class StopPayload(Exception):
        pass
    limits = namespace['LIMITS']
    source_sha = hashlib.sha256(raw_source).hexdigest()
    def run(mode):
        values, sizes, inodes, reads = {}, {}, {}, []
        def store(path, value, size=None):
            raw = json.dumps(value).encode()
            values[path] = raw
            sizes[path] = len(raw) if size is None else size
            inodes[path] = len(inodes)+1
            return dict(path=path, bytes=sizes[path], sha256=hashlib.sha256(raw).hexdigest())
        refs = {a:[] for a in ('control','candidate')}
        metadata = {a:[] for a in refs}
        for arm in refs:
            for rank in range(6):
                path='/RAM/'+arm+str(rank)+'.safetensors'
                sizes[path]=87681600;inodes[path]=len(inodes)+1
                ref=dict(path=path,bytes=sizes[path],sha256='a'*64)
                refs[arm].append(ref)
                metadata[arm].append(store('/RAM/'+arm+str(rank)+'.json',dict(payload=ref,rank=rank,arm=arm,parameter_names=['gradient'])))
        align=store('/RAM/alignment.json',dict(actual_metadata_alignment_passed=True,arrays_inspected=False,paired_gradient_count=1320,numerical_policy=dict(local_gradient_agreement_gate=None),producer_payload_refs=refs,ordered_parameter_names=['gradient'],example_joins=[dict(control_rank=i,candidate_rank=i) for i in range(6)]))
        review=store('/RAM/review.json',dict(passed=mode!='bad-review',reader_sha256=source_sha,payload_bytes_read=0))
        permit=dict(schema='sft31_retained_gradient_array_root_permit_v1',approved=mode!='bad-permit',limits=limits,reader_sha256=source_sha,numerical_qualification_authorized=False,independent_source_review=review,metadata_alignment=align,capture_metadata=metadata)
        if mode=='duplicate-path':
            refs['candidate'][5]=refs['control'][0]
            values[align['path']]=json.dumps(json.loads(values[align['path']])|dict(producer_payload_refs=refs)).encode()
            sizes[align['path']]=len(values[align['path']])
        if mode=='inode-alias':
            inodes[refs['candidate'][5]['path']]=inodes[refs['control'][0]['path']]
        if mode=='metadata-cap':
            sizes[metadata['candidate'][5]['path']]=8*2**20
        permit_ref=store('/RAM/permit.json',permit)
        class RAMPath:
            def __init__(self,path):self.path=str(path)
            def __str__(self):return self.path
            def __eq__(self,other):return self.path==str(other)
            def is_absolute(self):return self.path.startswith('/')
            def resolve(self):return self
            def exists(self):return False
            def stat(self):return SimpleNamespace(st_size=sizes[self.path],st_dev=1,st_ino=inodes[self.path],st_mtime_ns=1,st_ctime_ns=1)
            def read_bytes(self):require(self.path==str(SOURCE),'Only exact source bytes');return raw_source
        def pinned(ref,suffix,cap):
            if suffix=='.safetensors':
                reads.append(('payload',ref['path']))
                raise StopPayload()
            require(ref['bytes']==sizes[ref['path']]<=cap,'Synthetic metadata bounded pins')
            reads.append(('metadata',ref['path']))
            return values[ref['path']]
        saved={k:namespace[k] for k in ('Path','pinned','os','resource','signal','ENTRY')}
        argv=sys.argv
        namespace.update(Path=RAMPath,pinned=pinned,os=SimpleNamespace(sched_getaffinity=lambda _: {46},environ=os.environ),resource=SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda *_: None),signal=SimpleNamespace(SIGALRM=signal.SIGALRM,signal=lambda *_: None,alarm=lambda *_: None),ENTRY=RAMPath(SOURCE))
        sys.argv=['reader','--run','--permit','/RAM/permit.json','--permit-sha256',permit_ref['sha256'],'--output','/RAM/new.json']
        try:
            try:
                namespace['main']()
            except StopPayload:
                require(mode=='valid','Invalid fixture reached payload')
            except ValueError:
                require(mode!='valid','Valid RAM root fixture failed')
            else:
                raise AssertionError('Actual main must stop or reject before output')
        finally:
            namespace.update(saved);sys.argv=argv
        captured=[p for kind,p in reads if kind=='metadata' and p not in ('/RAM/permit.json','/RAM/review.json','/RAM/alignment.json')]
        if mode=='valid':
            require(len(captured)==len(set(captured))==12 and sum(kind=='payload' for kind,_ in reads)==1,'All twelve exact metadata records, stop before first payload bytes')
        else:
            require(not captured and not any(kind=='payload' for kind,_ in reads),'Reject invalid root/map/cap before capture or payload reads')
    for mode in ('valid','bad-permit','bad-review','duplicate-path','inode-alias','metadata-cap'):
        run(mode)
    return 5

def main():
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s source review')))
    signal.alarm(120)
    started = time.monotonic()
    raw_source = SOURCE.read_bytes()
    namespace = dict(__file__=str(SOURCE), __name__='synthetic_array_reader_review')
    exec(compile(raw_source, str(SOURCE), 'exec'), namespace)
    import numpy as np
    decode, represented, summarize = (namespace[k] for k in ('decode','represented','summarize'))
    checks = {}
    negatives = 0
    def rejected(callback):
        nonlocal negatives
        try:
            callback()
        except (ValueError, KeyError, TypeError, IndexError):
            negatives += 1
            return
        raise AssertionError('Expected rejected malformed physical tensor metadata')
    def fixture(header, values):
        encoded = json.dumps(header, separators=(',',':')).encode()
        return struct.pack('<Q', len(encoded)) + encoded + struct.pack('<'+'H'*len(values), *values)
    bits = [0, 0x8000, 0x3f80, 0xbf80, 1, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffc1]
    header = {'gradient':dict(dtype='BF16',shape=[2,6],data_offsets=[0,24])}
    metadata = dict(tensors=[dict(name='gradient',dtype='torch.bfloat16',shape=[2,6],bytes=24)])
    raw = fixture(header, bits)
    physical, start = decode(raw, metadata)
    actual = represented(np, raw, physical, start, 'gradient').ravel()
    for b, value in zip(bits, actual):
        expected = struct.unpack('<f', struct.pack('<I', b << 16))[0]
        require((math.isnan(expected) and np.isnan(value)) or float(value) == expected, 'Little-endian BF16 values')
        if expected == 0:
            require(bool(np.signbit(value)) == bool(b & 0x8000), 'Signed zero preserved')
    require(float(actual[4]) == 2**-133 and float(actual[5]) == -2**-133, 'BF16 subnormal scale')
    checks['BF16_sign_subnormal_normal_NaN_Inf_bits'] = True
    checks['physical_header_names_shapes_dtypes_bytes'] = True
    rejected(lambda: decode(b'123', metadata))
    rejected(lambda: decode(struct.pack('<Q',65537)+b'{}', metadata))
    for field, value in [('dtype','F32'),('shape',[3,6]),('data_offsets',[-1,23]),('data_offsets',[0,23]),('data_offsets',[0,26])]:
        h = json.loads(json.dumps(header));h['gradient'][field] = value
        rejected(lambda h=h: decode(fixture(h,bits),metadata))
    rejected(lambda: decode(fixture({'other':header['gradient']},bits),metadata))
    two = {'a':dict(dtype='BF16',shape=[2],data_offsets=[0,4]),'b':dict(dtype='BF16',shape=[2],data_offsets=[2,6])}
    meta_two = dict(tensors=[dict(name=n,dtype='torch.bfloat16',shape=[2],bytes=4) for n in ('a','b')])
    rejected(lambda: decode(fixture(two,[1,2,3]),meta_two))
    two['b']['data_offsets']=[6,10]
    rejected(lambda: decode(fixture(two,[1,2,3,4,5]),meta_two))
    rejected(lambda: decode(raw+b'00',metadata))
    checks['overlap_holes_trailing_bytes_and_bound_rejections'] = True
    stats = summarize(np, actual.reshape(2,6), actual.reshape(2,6))
    require(stats['finite_comparison_available'] is False and stats['control']['nan']==2 and stats['control']['positive_inf']==1 and stats['control']['negative_inf']==1, 'Nonfinite distributions without promotion')
    finite = summarize(np, np.array([[1.,2.,0.]],dtype=np.float32),np.array([[1.,3.,0.]],dtype=np.float32))
    require(finite['exact_equal_coordinates']==2 and finite['max_abs_difference']==1 and finite['local_gradient_agreement_gate'] is None and finite['absolute_reference_available'] is False, 'Difference scope diagnostic only')
    checks['finite_difference_diagnostics_and_no_agreement_gate'] = True
    duplicate = b'{"gradient":{"dtype":"BF16","shape":[2,6],"data_offsets":[0,24]},"gradient":{"dtype":"BF16","shape":[2,6],"data_offsets":[0,24]}}'
    dup_raw = struct.pack('<Q',len(duplicate))+duplicate+struct.pack('<12H',*bits)
    rejected(lambda:decode(dup_raw,metadata))
    bool_header={'gradient':dict(dtype='BF16',shape=[True,2],data_offsets=[0,4])}
    bool_meta=dict(tensors=[dict(name='gradient',dtype='torch.bfloat16',shape=[1,2],bytes=4)])
    rejected(lambda:decode(fixture(bool_header,[0x3f80,0x4000]),bool_meta))
    checks['duplicate_key_and_boolean_shape_rejected'] = True
    maximum=np.array([[float.fromhex('0x1.fep127'),-float.fromhex('0x1.fep127')]],dtype=np.float32)
    with np.errstate(over='raise',invalid='raise'):
        extreme=summarize(np,maximum,-maximum)
    require(math.isclose(extreme['max_abs_difference'],2*float(maximum[0,0])) and extreme['changed_sign_nonzero']==2,'Finite BF16 extremes remain finite diagnostic values')
    json.dumps(extreme,allow_nan=False,default=lambda n:int(n))
    small=np.float32(struct.unpack('<f',struct.pack('<I',0x0da2<<16))[0])
    mixed_a=np.array([[maximum[0,0],small]],dtype=np.float32);mixed_b=mixed_a.copy();mixed_b[0,1]=small*2
    mixed=summarize(np,mixed_a,mixed_b)
    require(mixed['max_abs_difference']==float(small) and mixed['largest3_differences'][0]['index']==[0,1] and mixed['L2_difference']==float(small),'Tiny BF16 change beside unchanged extreme is retained')
    subnormal=summarize(np,np.array([[0.]],dtype=np.float32),np.array([[2**-133]],dtype=np.float32))
    require(subnormal['max_abs_difference']==2**-133 and subnormal['L2_difference']==2**-133,'Minimum BF16 subnormal difference retained')
    zero=summarize(np,np.zeros((2,3),dtype=np.float32),np.zeros((2,3),dtype=np.float32))
    require(zero['max_abs_difference']==0 and zero['zero_control_rows']==2 and zero['relative_L2_difference'] is None,'Zero rows/undefined relative error explicit')
    checks['overflow_dynamic_range_subnormal_and_zero_diagnostics'] = True
    with tempfile.TemporaryDirectory(prefix='sft_pair_array_review_') as directory:
        path=Path(directory)/'tiny.safetensors';path.write_bytes(raw)
        ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        require(namespace['pinned'](ref,'.safetensors',1024)==raw,'Real FD/path full synthetic read and hash')
        rejected(lambda:namespace['pinned']({**ref,'sha256':'0'*64},'.safetensors',1024))
        rejected(lambda:namespace['pinned'](ref,'.safetensors',1))
        alias=path.with_name('symlink.safetensors');alias.symlink_to(path)
        rejected(lambda:namespace['pinned']({**ref,'path':str(alias)},'.safetensors',1024))
    checks['real_synthetic_FD_path_stat_SHA_caps'] = True
    negatives+=main_preflight(namespace,raw_source)
    checks['actual_main_root_review_metadata_cap_and_12_inode_unique_preflight_RAM'] = True
    checks['one_read_call_per_original_example_pair_source'] = b"Each payload occurs in exactly one original-example pair" in raw_source and b"Twelve distinct paths and physical payload files" in raw_source
    out=io.StringIO();argv=sys.argv
    try:
        sys.argv=['reader']
        with redirect_stdout(out):namespace['main']()
    finally:sys.argv=argv
    require(json.loads(out.getvalue())==dict(default_off=True,payload_reads=0),'Real CLI default off with sanitized argv')
    checks['actual_default_off'] = True
    require(SOURCE.read_bytes()==raw_source,'Root draft remained identical for focused review')
    require(not set(sys.modules)&{'torch','triton','safetensors'},'No GPU framework or real payload imports')
    result=dict(schema='sft31_gradient_array_reader_independent_source_review_v1',passed=True,source_review_passed=True,reader_sha256=hashlib.sha256(raw_source).hexdigest(),reader=dict(path=str(SOURCE),bytes=len(raw_source)),payload_bytes_read=0,synthetic_payload_bytes_only=True,checks=checks,negative_controls=negatives,blockers=[],actual_numerical_qualified=False,actual_array_authority_used=False,elapsed_seconds=time.monotonic()-started,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    target=HERE/(PREFIX+'array-reader-independent-review-v1.json')
    with target.open('x') as handle:
        json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    signal.alarm(0)
    print(json.dumps({k:result[k] for k in ('passed','reader_sha256','payload_bytes_read','negative_controls','elapsed_seconds')}))

if __name__=='__main__':
    main()
