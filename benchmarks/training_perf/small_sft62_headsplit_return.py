"""Keep static shared/register return branches distinct and match32-wide swizzling."""
import linecache
from pathlib import Path
from types import ModuleType

import small_sft62_headsplit_forward as original
from small_sft62_sustained_worker import replace_exact

text = replace_exact(Path(original.__file__).read_text(), [
    ('    return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))',
     '    else:\n        return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))'),
    ('gl.SwizzledSharedLayout(8,1,8,[2,1,0])', 'gl.SwizzledSharedLayout(8,1,4,[2,1,0])')])
name = __file__+':kernel'
linecache.cache[name] = (len(text), None, text.splitlines(True), name)
module = ModuleType('headsplit_explicit_shared_branch')
exec(compile(text, name, 'exec'), module.__dict__)
kernel = module.kernel


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
