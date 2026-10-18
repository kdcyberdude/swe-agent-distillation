"""Close original primal cost gates plus actual N32 JIT work/resources."""
from pathlib import Path

if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_gluon_shared_query_readout.py').read_text()
    source = original
    for before,after in [
        ('small-sft70-gluon-shared-query-GPU-20261018-v1','small-sft70-gluon-shared-N32-GPU-20261018-v1'),
        ('gluon-shared-query-GPU-v1','gluon-shared-N32-GPU-v1'),
        ('gluon_shared_query_GPU_closed_v1.json','gluon_shared_n32_GPU_closed_v1.json'),
    ]:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    assert source.count("'shared_query'")>=5
    source = source.replace("'shared_query'","'shared_n32'")
    before = "        candidate = cases['shared_n32']\n"
    after = before+'''        import re
        import small_sft_gluon_shared_n32 as implementation
        assert report['passed'] and report['configs']=={'shared_n32':[64,32,8,512,False]}
        assert report['kernel_source_sha256']==hashlib.sha256(implementation.source().encode()).hexdigest()
        assert candidate['kernel_resources']==dict(registers=254,spills=0,shared_bytes=73728)
        allocation=report['allocator']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert max(allocation[k] for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))<=12*2**30
        arch=120 if device==0 else 89
        offline=OUTPUT/'gluon-shared-N32-CPU-v2/offline'/f'sm{arch}'
        assert report['offline_cubin_sha256']==sha(offline/'forward.cubin')
        proof=json.loads((offline/'result.json').read_text())
        assert proof['eligible_for_GPU'] and proof['original_MMA_work_preserved']
        counts=dict(QK=0,PV=0,unclassified=0)
        location=None
        lines=implementation.source().splitlines()
        actual_ptx=path.parent/'candidate.ptx'
        for line in actual_ptx.read_text().splitlines():
            match=re.search(r'\\.loc\\s+(\\d+)\\s+(\\d+)',line)
            if match:location=tuple(map(int,match.groups()))
            if 'mma.sync.' not in line:continue
            assert '.f32.bf16.bf16.f32' in line
            origin=lines[location[1]-1] if location and location[0]==1 and 0<location[1]<=len(lines) else ''
            name='QK' if 'score = mma_v2(' in origin else 'PV' if re.search(r'n[0-3] = mma_v2\\(',origin) else 'unclassified'
            counts[name]+=1
        assert counts==dict(QK=64,PV=64,unclassified=0)
'''
    assert source.count(before)==1
    source = source.replace(before,after,1)
    before = "            report_sha256=sha(path)))"
    after = "            actual_MMA_by_product_per32keys=counts,actual_cubin_matches_offline=candidate['cubin_sha256']==report['offline_cubin_sha256'],actual_PTX_sha256=sha(actual_ptx),report_sha256=sha(path)))"
    assert source.count(before)==1
    source = source.replace(before,after,1)
    exec(compile(source,__file__+':closed-readout','exec'))
