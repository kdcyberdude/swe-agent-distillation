"""Cross-SM full MLP forward gate with original128-CTA Marlin on the helper.

Only the first forward is a proposed remote workload. All future checkpoint
recomputation and backward stay on the sender. Cross-SM backward differences
are retained as diagnostics and do not authorize moving any backward work.
"""
from contextlib import contextmanager
import argparse
import inspect
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_mlp_peer_probe as parent
    from . import large_sft_marlin_common_grid as common
except ImportError:
    import large_sft_mlp_peer_probe as parent
    import large_sft_marlin_common_grid as common

base = parent.base
FORWARD_KEYS = ('gate','up','activated','hidden','Y')


@contextmanager
def grid_scope(torch,card,plan,report):
    if card == 2:
        yield dict(enabled=False,restored=True)
        return
    assert card == 5
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    backend = common.bind(torch,plan['Marlin_upstream_directory'],plan['Marlin_common_grid_build_directory'])
    if 'compiled_grid128' not in report:
        report['compiled_grid128'] = dict(binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
            device_evidence=backend.original_evidence(0),kernel_grid_CTAs=128,
            source_sha256={str(p):base.sha(p) for p in Path(plan['Marlin_common_grid_build_directory']).iterdir()
                if p.suffix in ('.cu','.cpp','.h')})
    with common.scope(torch,marlin,backend) as stats:yield stats


def forward_time(torch,native,reuse,weights,specs,inputs,plan,card,report):
    def operation():
        with torch.no_grad(),grid_scope(torch,card,plan,report),reuse.sibling_output_reuse(native,True) as (_,begin,end):
            begin(dict(path=specs['gate']['path'],stems=list(specs['gate']['group_stems'])),inputs)
            gate = native.NativeMarlinFixedBase.apply(inputs,weights['gate'],specs['gate'])
            up = native.NativeMarlinFixedBase.apply(inputs,weights['up'],specs['up'])
            hidden = torch.nn.functional.gelu(gate,approximate='tanh')*up
            end()
            return native.NativeMarlinFixedBase.apply(hidden,weights['down'],specs['down'])
    return parent.parent.timed(torch,operation)


def source():
    original = inspect.getsource(parent.member)
    seams = (
        ("TimeoutError('120second peer-MLP member')","TimeoutError('210second common-grid member')"),
        ('    signal.alarm(120)\n','    signal.alarm(210)\n'),
        ('            x = inputs.detach().requires_grad_()\n',
         '''            if name == 'dense':
                generator = torch.Generator().manual_seed(41)
                selected = torch.randn(inputs.shape,generator=generator,dtype=torch.bfloat16).cuda()
            else:selected = inputs
            x = selected.detach().requires_grad_()
'''),
        ('            with reuse.sibling_output_reuse(native,True) as (reuse_stats,begin,end):\n',
         '            with _grid_scope(torch,card,plan,report) as grid_stats, reuse.sibling_output_reuse(native,True) as (reuse_stats,begin,end):\n'),
        ("            passed = all(same.values()) and all(c['finite'] and c['relative_L2'] <= .005\n",
         "            forward_bits = all(same[key] for key in _forward_keys) if card == 5 else True\n"
         "            passed = forward_bits and all(c['finite'] and c['relative_L2'] <= .005\n"),
        ("            report['cases'].append(dict(layer=layer,incoming=name,all_tensor_bytes_equal_gpu2=same,\n"
         '                comparisons=checks,reuse=reuse_stats,passed=passed))\n',
         "            timing = _forward_time(torch,native,reuse,weights,specs,x.detach(),plan,card,report)\n"
         "            report['cases'].append(dict(layer=layer,incoming=name,all_tensor_bytes_equal_gpu2=same,\n"
         '                comparisons=checks,reuse=reuse_stats,passed=passed,grid_scope=grid_stats,\n'
         '                all_first_forward_bytes_equal_gpu2=forward_bits,backward_migration_admitted=False,forward_timing=timing))\n'),
        ("'Cross-SM MLP byte or fixed FP64 primitive gate failed'",
         "'Common-grid first-forward byte or unchanged fixed FP64 primitive gate failed'"))
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original
    return changed


def member(plan,output,card):
    namespace = {**vars(parent),'_grid_scope':grid_scope,'_forward_keys':FORWARD_KEYS,
        '_forward_time':forward_time,'__doc__':__doc__}
    exec(compile(source(),__file__+':first_forward_only','exec'),namespace)
    return namespace['member'](plan,output,card)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--member',type=int,choices=(2,5))
    args = parser.parse_args();plan = base.read(args.plan)
    if args.member is not None:member(plan,args.output,args.member)
    else:
        for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
        for card in (2,5):
            subprocess.run([sys.executable,__file__,'--plan',str(args.plan),'--output',str(args.output),
                '--member',str(card)],check=True,timeout=90 if card == 2 else 220)
        rows = [base.read(args.output/f'gpu{card}.result.json') for card in (2,5)]
        assert all(row['complete'] and row['passed'] for row in rows)
        base.write(args.output/'result.json',dict(schema='large_sft_Marlin_common_grid_forward_gate_v1',
            ranks=rows,source_sha256=plan['source_sha256'],passed=True,scope=__doc__,
            first_forward_only=True,backward_migration_admitted=False,MFU_qualified=False,training_quality_qualified=False))
