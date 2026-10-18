"""One two-target resource gate for a derived shared-Q/key32 warp balance."""
import inspect
from pathlib import Path

import small_sft_gluon_query_cpu as parent


def offline(output):
    import json
    import re
    import small_sft_gluon_shared_n32 as candidate
    original = inspect.getsource(parent.offline)
    edits = [
        ("    if shared_query:\n        import small_sft_gluon_shared_query as candidate\n    else:\n        import small_sft_gluon_query as candidate",
         '    import small_sft_gluon_shared_n32 as candidate\n    shared_query = True'),
        ('len(mma)/32','len(mma)*2/64'),
        ("            assert before_loop.count('tt.load')==4",
         "            assert before_loop.count('tt.load')==4\n            assert ir.count('tt.dot')==8 and ir.count('scf.for')==1\n            assert 'warpsPerCTA = [4, 2]' in ir and 'warpsPerCTA = [1, 8]' in ir"),
        ("query_storage='shared' if shared_query else 'register_operands'",
         "query_storage='shared_M64_N32_QK4x2_PV1x8'"),
        ('One M32N64W8 explicit-layout candidate',
         'One M64N32W8 shared-Q QK4x2/PV1x8 candidate;128 static MMA per32keys equals original256 per64keys'),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==original
    scope = {**vars(parent),'__file__':__file__}
    exec(compile(source,__file__+':offline','exec'),scope)
    scope['offline'](output)
    gate = json.loads((output/'gate.json').read_text())
    lines = candidate.source().splitlines()
    for row in gate['rows']:
        if not row['compiled']:continue
        counts = dict(QK=0,PV=0,unclassified=0)
        location = None
        for line in (output/f"sm{row['arch']}"/'forward.ptx').read_text().splitlines():
            match = re.search(r'\.loc\s+(\d+)\s+(\d+)',line)
            if match:location = tuple(map(int,match.groups()))
            if 'mma.sync.' not in line:continue
            origin = lines[location[1]-1] if location and location[0]==1 and 0<location[1]<=len(lines) else ''
            name = 'QK' if 'score = mma_v2(' in origin else 'PV' if re.search(r'n[0-3] = mma_v2\(',origin) else 'unclassified'
            counts[name] += 1
        row['MMA_by_product_per_32_keys'] = counts
        row['original_MMA_work_preserved'] = counts==dict(QK=64,PV=64,unclassified=0)
        row['eligible_for_GPU'] &= row['original_MMA_work_preserved']
        (output/f"sm{row['arch']}"/'result.json').write_text(json.dumps(row,indent=2)+'\n')
    (output/'gate.json').write_text(json.dumps(gate,indent=2)+'\n')


if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_gluon_shared_native_pv_cpu.py').read_text()
    start,end = original.index('def offline(output):'),original.index("if __name__=='__main__':")
    before = original[start:end]
    source = original.replace(before,inspect.getsource(offline)+'\n\n',1)
    source = source.replace('test_small_sft_gluon_shared_native_pv.py','test_small_sft_gluon_shared_n32.py')
    exec(compile(source,__file__+':CPU','exec'))
