"""Control-relative admission for the already compiled16warp/32key alternative."""
from pathlib import Path

import small_sft62_headsplit_resource_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ("proof['static_BF16_F32_MMA_sites']!=256","proof['static_BF16_F32_MMA_sites']!=64"),
        ('Original compiled full8warp BF16/F32 work proof required',
         'Original compiled64sites/16warps/32key BF16/F32 full-work proof required'),
        ("candidate['registers']==proof['registers']<=native['registers']==255",
         "candidate['registers']==proof['registers']<=128 and native['registers']==255"),
        ('Prospective control-relative component resource screen: exact already-compiled all-shared8warp fullD512 primal, same255registers/singleCTA and24Bstack versus actual native40Bstack.',
         'Prospective control-relative component resource screen: exact already-compiled all-shared16warp/32key fullD512 primal,128regs/thread fits64Kregisterfile,16Bstack perthread/8KiB per512threadblock versus native40B perthread/10KiB per256threadblock. Same singleCTA/shared-memory capacity;16 rather than8 activewarps. FullQK/PV work unchanged.')])
    exec(compile(source,__file__+':CPU','exec'),globals())
