"""Full32K original FP32 gates and3+5 replay geometry, fused half/BF16 boundaries."""
from pathlib import Path
source=Path(__file__).with_name('small_sft50_mlp_geometry_probe.py').read_text()
source=source.replace("HERE/'small_sft50_half_cached_owned.py'","HERE/'small_sft50_half_epilogues_scale.py'")
start=source.index('            mm=lambda');end=source.index('        refy=[]',start)
source=source[:start]+'''            if mode=='half':
                ys=[half.forward(torch,p,wg,wu,wd) for p in x.split(chunk,dim=1)]
                dx=[half.input_vjp(torch,p,dy,wg,wu,wd) for p,dy in zip(x.split(chunk,dim=1),g.split(chunk,dim=1))]
                return torch.cat(ys,1),torch.cat(dx,1)
'''+source[start:end]+source[end:]
start=source.index("        for mode,chunk in [");end=source.index(':\n',start)
source=source[:start]+"        for mode,chunk in [('native',1024),('half',1024)]"+source[end:]
exec(compile(source,__file__,'exec'))
