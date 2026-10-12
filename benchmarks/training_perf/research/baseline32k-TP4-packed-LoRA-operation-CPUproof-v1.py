"""CPU-only canonical nibble/layout, logical r32 VJP and native-source preflight."""
import ast, hashlib, importlib.util, json, math, pathlib, resource, struct, subprocess, sys, time, types
H=pathlib.Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
WORKER=H/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mat(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def trans(a):return list(map(list,zip(*a)))
def add(a,b):return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def mul(a,s):return [[x*s for x in row] for row in a]
def sum_matrices(values):
    total=[[0. for _ in values[0][0]] for _ in values[0]]
    for value in values:total=add(total,value)
    return total
def oracle(x,w,a,b,g):
    z=mat(x,trans(a));gb=mat(g,b)
    return dict(Y=add(mat(x,trans(w)),mul(mat(z,trans(b)),2)),dX=add(mat(g,w),mul(mat(gb,a),2)),dA=mul(mat(trans(gb),x),2),dB=mul(mat(trans(g),z),2))
def run():
    started=time.monotonic();spec=importlib.util.spec_from_file_location('packed_operation',WORKER);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker);checks=[]
    audit_path=H/'baseline32k-TP4-packed-LoRA-sharding-source-audit-v1.json';audit=json.loads(audit_path.read_text())
    for ref in audit['evidence']:assert sha(pathlib.Path(ref['path']))==ref['sha256']
    model=B/'unsloth-large-package-source-v1/unsloth/models/compressed_tensors_int4.py';kernel=B/'unsloth-large-package-source-v1/unsloth/kernels/int4_packed.py'
    assert sha(model)==worker.MODEL_SHA and sha(kernel)==worker.KERNEL_SHA
    text=model.read_text();call='\npatch_peft_merge_for_int4_packed_linears()\n';assert text.count(call)==1;changed=text.replace(call,'\n');assert changed+'patch_peft_merge_for_int4_packed_linears()\n'==text
    def classes(src):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(src).body if isinstance(n,ast.ClassDef)}
    assert classes(text)==classes(changed)
    def all_code(code):
        result={}
        def walk(c,path):
            for child in c.co_consts:
                if isinstance(child,types.CodeType):
                    key=path+'/'+child.co_name;result[key]=(child.co_code,tuple(v for v in child.co_consts if not isinstance(v,types.CodeType)),child.co_names,child.co_freevars);walk(child,key)
        walk(code,'');return result
    assert all_code(compile(text,str(model),'exec',dont_inherit=True))==all_code(compile(changed,str(model),'exec',dont_inherit=True))
    checks.append('Native private model omits only unrelated global PEFT merge-hook installer; all class AST/nested bytecodes unchanged')
    count=0
    for o in range(512):
        for word_index in range(64):
            bits=sum(((13*o+5*(word_index*8+j))%16)<<(4*j) for j in range(8));signed=bits if bits<2**31 else bits-2**32
            for j in range(8):
                k=word_index*8+j;assert worker.nibble(signed,k)==(13*o+5*k)%16-8
                rank=k//128;local=k%128;assert local//32+rank*4==k//32
                count+=1
    def bf16(value):
        bits=struct.unpack('<I',struct.pack('<f',value))[0];bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000;return struct.unpack('<f',struct.pack('<I',bits))[0]
    assert bf16(7*(127/1024))!=7*(127/1024)
    assert bf16(bf16(7*(127/1024)))==bf16(7*(127/1024))
    checks.append('262144 signed-nibble/group32 shard-address checks and BF16 scale/product rounding witness')
    M,I,O,r=2,128,8,32
    x=[[((m*I+k)*3)%5-2 for k in range(I)] for m in range(M)]
    w=[[((13*o+5*k)%16-8)/16 for k in range(I)] for o in range(O)]
    a=[[((u*I+k)*7)%3-1 for k in range(I)] for u in range(r)]
    b=[[((o*r+u)*11)%3-1 for u in range(r)] for o in range(O)]
    g=[[(((m*O+o)*5)%7-3)/8 for o in range(O)] for m in range(M)]
    for zero in (False,True):
        bb=[[0]*r for _ in range(O)] if zero else b;whole=oracle(x,w,a,bb,g)
        cols=[];rows=[]
        for lo,hi in worker.boundaries(O,I,'column'):cols.append(oracle(x,w[lo:hi],a,bb[lo:hi],[line[lo:hi] for line in g]))
        for lo,hi in worker.boundaries(O,I,'row'):rows.append(oracle([line[lo:hi] for line in x],[line[lo:hi] for line in w],[line[lo:hi] for line in a],bb,g))
        column=dict(Y=[sum([part['Y'][m] for part in cols],[]) for m in range(M)],dX=sum_matrices([p['dX'] for p in cols]),dA=sum_matrices([p['dA'] for p in cols]),dB=sum([p['dB'] for p in cols],[]))
        row=dict(Y=sum_matrices([p['Y'] for p in rows]),dX=[sum([p['dX'][m] for p in rows],[]) for m in range(M)],dA=[sum([p['dA'][u] for p in rows],[]) for u in range(r)],dB=sum_matrices([p['dB'] for p in rows]))
        assert whole==column==row
        assert not zero or all(v==0 for line in whole['dA'] for v in line)
        logical=sum(v*v for name in ('dA','dB') for line in whole[name] for v in line)
        assert logical==sum(v*v for name in ('dA','dB') for line in column[name] for v in line)==sum(v*v for name in ('dA','dB') for line in row[name] for v in line)
    # Independent directional derivative checks against a scalar objective, including boundary coordinates.
    for kind,index in [('x',(0,0)),('x',(1,127)),('a',(0,0)),('a',(31,127)),('b',(0,0)),('b',(7,31))]:
        values={'x':x,'a':a,'b':b};target=values[kind];i,j=index;saved=target[i][j]
        def objective():
            Y=oracle(x,w,a,b,g)['Y'];return sum(Y[m][o]*g[m][o] for m in range(M) for o in range(O))
        target[i][j]=saved+.5;plus=objective();target[i][j]=saved-.5;minus=objective();target[i][j]=saved
        assert plus-minus==oracle(x,w,a,b,g)[{'x':'dX','a':'dA','b':'dB'}[kind]][i][j]
    checks.append('r32 nonzero/zero-B exact column/row FW+dX+dA+dB SUM algebra, logical norm once, independent six-coordinate directional derivatives')
    negatives=0
    for shape in ((8,128,'bad'),(7,128,'column'),(8,132,'row')):
        try:worker.boundaries(*shape)
        except AssertionError:negatives+=1
        else:raise AssertionError('Invalid ownership/group alignment accepted')
    result=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,check=True);assert json.loads(result.stdout)['default_off'] is True
    assert not any(name in sys.modules for name in ('torch','triton','numpy'))
    checks.append('Unsupported sharding rejected; actual default-off source invocation; no framework imports')
    return dict(schema=1,passed=True,checks=checks,worker_sha256=sha(WORKER),source_audit_sha256=sha(audit_path),CPUproof_source_sha256=sha(pathlib.Path(__file__)),nibble_group_checks=count,alignment_negative_checks=negatives,seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,qualification=dict(CPU_index_math_and_source_preflight=True,actual_native_GPU_packed=False,actual_BF16_VJP=False,actual_TP4_collective=False,active_PEFT_route=False,optimizer=False,quality=False))
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));out=H/'baseline32k-TP4-packed-LoRA-operation-CPUproof-v1.json';assert not out.exists();result=run();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'seconds':result['seconds'],'checks':len(result['checks'])}))
