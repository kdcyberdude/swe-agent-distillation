"""FP16 short partials only for excluded QK replay; useful products stay BF16/F32."""
from types import FunctionType

try:
    from . import small_sft_gradient_layout as parent
except ImportError:
    import small_sft_gradient_layout as parent

BEFORE = '            score=tl.dot(q,k,score)'
AFTER = '            score=score+tl.dot(q.to(tl.float16),k.to(tl.float16),out_dtype=tl.float16).to(tl.float32)'
LOOP_BEFORE = '    if tl.sum(active.to(tl.int32),0)>0:\n        for block in range(512//BK):\n            d=block*BK+features'
LOOP_AFTER = '    if tl.sum(active.to(tl.int32),0)>0:\n        for replay_block in tl.static_range(512//BK):\n            d=replay_block*BK+features'


def rewrite(source):
    if source.count(BEFORE) != 1 or source.count(LOOP_BEFORE) != 1:
        raise ValueError('Exact conditional QK replay required')
    changed = source.replace(BEFORE,AFTER,1).replace(LOOP_BEFORE,LOOP_AFTER,1)
    if changed.replace(LOOP_AFTER,LOOP_BEFORE,1).replace(AFTER,BEFORE,1) != source:
        raise ValueError('QK replay source inverse failed')
    return changed


def build(torch, *, column_output=False, arena=None, register=False):
    if column_output is not False:
        raise ValueError('Original row output and query/head schedule required')

    def load(path,name):
        module = parent.load(path,name)
        if path.name == 'small_sft_sparse_score.py':
            original = module.rewrite
            module.rewrite = lambda source:rewrite(original(source))
        return module
    private = FunctionType(parent.build.__code__,{**vars(parent),'load':load})
    private.__kwdefaults__ = dict(parent.build.__kwdefaults__)
    result = private(torch,column_output=False,arena=arena,register=register)
    result.proof['excluded_QK_short_FP16_partials'] = True
    result.proof['excluded_QK_explicit_unroll'] = True
    return result
