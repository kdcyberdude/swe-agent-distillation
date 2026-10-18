"""Complete wall-only paired operation with lazy NCCL and CPU NVTX scopes."""
import inspect

import small_sft_head_pair_wall_probe as wall

parent = wall.parent
EDITS = [
    ('from small_sft_head_pair_batched import HeadPair',
     'from small_sft_head_pair_nvtx import HeadPair'),
    ("dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=120))",
     "dist.init_process_group('nccl',timeout=timedelta(seconds=120))"),
    ('report=dict(wall_only_timing=True,',
     "report=dict(nsys_diagnostic=True,group_initialization='lazy_like_SFT',wall_only_timing=True,"),
    ('for _ in range(7):', 'for _ in range(21):'),
    ('for i in range(7)]', 'for i in range(21)]'),
    ('                result=execute(implementation)',
     "                torch.cuda.nvtx.range_push(label+'/sample_'+str(_))\n                result=execute(implementation)"),
    ('                del result',
     '                torch.cuda.nvtx.range_pop()\n                del result'),
]


def rewrite(source):
    source = wall.rewrite(source)
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact complete wall-only timing source required')
        source = source.replace(before, after, 1)
    begin = source.index('        for label,implementation in ')
    end = source.index("        report['allocator']=", begin)
    # Rank0 alone controls process-tree capture. Both ranks must have submitted
    # all activity before it closes the capture; this fence is outside samples.
    source = (source[:begin]+
              "        if rank==0:torch.cuda.nvtx.range_push('head_pair.measurements')\n"+
              source[begin:end]+
              '        dist.barrier(group=group);torch.cuda.synchronize()\n'+
              '        if rank==0:torch.cuda.nvtx.range_pop()\n'+source[end:])
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':nsys', 'exec'), scope)
    scope['main']()
