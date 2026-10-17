"""Independent standard-library original-byte, domain and FP64 oracle audit."""
import argparse,hashlib,json,math,struct
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def fp8(i):
    e=(i>>3)&15;m=i&7;s=-1. if i&128 else 1.
    return math.nan if e==15 and m==7 else s*(m*2.**-9 if not e else (1.+m/8.)*2.**(e-7))
def bf16_round(x):
    bits=struct.unpack('<I',struct.pack('<f',x))[0];bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]
def audit(root):
    m=json.loads((root/'manifest.json').read_text());model=Path(m['checkpoint']['path']);s=model.stat()
    assert list((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns))==m['checkpoint']['identity']
    capture=Path(m['capture']['path']);assert sha(capture.read_bytes())==m['capture']['sha256']
    with model.open('rb') as source:
        size=struct.unpack('<Q',source.read(8))[0];assert sha(source.read(size))==m['checkpoint']['header_sha256']
        for filename,ranges in m['original_ranges'].items():
            original=[]
            for r in ranges:
                source.seek(r['offset']);raw=source.read(r['bytes']);assert sha(raw)==r['sha256'];original.append(raw)
            assert b''.join(original)==(root/filename).read_bytes()
    for name,record in m['files'].items():
        raw=(root/name).read_bytes();assert len(raw)==record['bytes'] and sha(raw)==record['sha256']
    results=[];table=[fp8(i) for i in range(256)]
    for k in (128,17408):
        kg=k//128;a=(root/f'a_k{k}.bin').read_bytes();w=(root/f'w_k{k}.bin').read_bytes()
        sa=[v[0] for v in struct.iter_unpack('<f',(root/f'as_k{k}.bin').read_bytes())]
        ws=[v[0] for v in struct.iter_unpack('<f',(root/f'ws_native_k{k}.f32').read_bytes())]
        original=(root/f'ws_original_k{k}.bf16').read_bytes()
        assert b''.join(struct.pack('<I',v[0]<<16) for v in struct.iter_unpack('<H',original))==(root/f'ws_native_k{k}.f32').read_bytes()
        assert all(math.isfinite(table[i]) for i in a+w)
        assert all(math.isfinite(v) and v>0 for v in sa+ws)
        ar=[[table[a[r*k+c]]*sa[r*kg+c//128] for c in range(k)] for r in range(5)]
        reference=[0.]*320
        for n in range(64):
            wr=[table[w[n*k+c]]*ws[c//128] for c in range(k)]
            for row in range(5):reference[row*64+n]=math.fsum(x*y for x,y in zip(ar[row],wr))
        rms=math.sqrt(math.fsum(v*v for v in reference)/len(reference));assert rms>0 and all(math.isfinite(v) for v in reference)
        floor=max(abs(bf16_round(v)-v) for v in reference)/rms
        assert floor<=.1
        raw=struct.pack('<'+'d'*len(reference),*reference);filename=f'FP64_reference_k{k}.bin';(root/filename).write_bytes(raw)
        results.append(dict(M=5,N=64,K=k,reference_RMS=rms,nearest_BF16_max_error_over_RMS=floor,finite_original_operands=True,positive_original_scales=True,
          reference=dict(path=filename,dtype='F64',sha256=sha(raw)),scope='FP64 represented-product oracle and output representability floor only; no device/native arithmetic equivalence'))
    return dict(CPU_only=True,Torch_imports=0,CUDA_imports=0,all_original_blob_and_source_ranges_verified=True,results=results,
      source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes()),str(root/'manifest.json'):sha((root/'manifest.json').read_bytes())})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    r=audit(a.input);a.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
