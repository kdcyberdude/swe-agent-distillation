"""Bounded exact native-GELU fusion pilot on the six-GPU-cache control."""
from contextlib import contextmanager
import inspect
import linecache
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_smaller_gpu_cache_run as parent
    from . import large_sft_native_gelu_product as product
except ImportError:
    import large_sft_smaller_gpu_cache_run as parent
    import large_sft_native_gelu_product as product

base = parent.base
paired = parent.parent.parent.mlp
REPORTS = []


def forward_source():
    original = inspect.getsource(paired.forward)
    before = '''            if torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                intermediate = checkpoint(lambda g,u:module.act_fn(g)*u,gate_value,up_value,
                    use_reentrant=False,preserve_rng_state=False)
            else:intermediate = module.act_fn(gate_value)*up_value
'''
    after = '            intermediate = _native_product(gate_value,up_value)\n'
    assert original.count(before) == 1
    changed = original.replace(before,after)
    assert changed.replace(after,before) == original, 'Only paired activation product changes'
    return changed


@contextmanager
def scoped(plan):
    original = paired.binding
    @contextmanager
    def binding(policy,torch,weights,current_plan):
        rank,index = weights.backend.owner.device.index,len(REPORTS)
        row = dict(rank=rank,objective=index,forward_calls=0,backward_calls=0,
            warm_forward_calls_checked=0,warm_backward_calls_checked=0,closed=False)
        REPORTS.append(row)
        if rank not in (2,3,4):
            with original(policy,torch,weights,current_plan) as stats:yield stats
            row['closed'] = True
            return
        backend = product.bind(torch,plan['native_gelu_source'],plan['native_gelu_license'],
            plan['native_gelu_build_directory'])
        warm = index == 0
        def forward(gate,up,debug):
            result,activation = backend.forward(gate,up,warm)
            if warm:
                expected = torch.nn.functional.gelu(gate,approximate='tanh')
                assert torch.equal(activation.view(torch.int16),expected.view(torch.int16)), 'Warm fused GELU bytes differ'
                assert torch.equal(result.view(torch.int16),(expected*up).view(torch.int16)), 'Warm fused product bytes differ'
                row['warm_forward_calls_checked'] += 1
            row['forward_calls'] += 1
            return result,activation
        def backward(gate,up,incoming,debug):
            gg,gu,ga = backend.backward(gate,up,incoming,warm)
            if warm:
                expected_ga = incoming*up
                expected_gg = torch.ops.aten.gelu_backward(expected_ga,gate,approximate='tanh')
                expected_gu = incoming*torch.nn.functional.gelu(gate,approximate='tanh')
                assert all(torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in
                    ((gg,expected_gg),(gu,expected_gu),(ga,expected_ga))), 'Warm fused GELU/multiply VJP bytes differ'
                row['warm_backward_calls_checked'] += 1
            row['backward_calls'] += 1
            return gg,gu,ga
        native_product = product.create(torch,SimpleNamespace(forward=forward,backward=backward))
        source = forward_source()
        filename = __file__+':native_product_inverse'
        linecache.cache[filename] = (len(source),None,source.splitlines(True),filename)
        namespace = {**vars(paired),'_native_product':native_product}
        exec(compile(source,filename,'exec'),namespace)
        selected = contextmanager(FunctionType(original.__wrapped__.__code__,
            {**vars(paired),'forward':namespace['forward']},'binding'))
        with selected(policy,torch,weights,current_plan) as stats:
            stats['activation_product_checkpoint'] = False
            stats['native_GELU_product_custom_autograd'] = True
            yield stats
        assert row['forward_calls'] == 1800 and row['backward_calls'] == 900
        assert row['warm_forward_calls_checked'] == (1800 if warm else 0)
        assert row['warm_backward_calls_checked'] == (900 if warm else 0)
        row['closed'] = True
    paired.binding = binding
    try:yield
    finally:
        assert paired.binding is binding
        paired.binding = original


def rank_main(plan,output):
    try:
        with scoped(plan):result = parent.rank_main(plan,output)
        assert len(REPORTS) == 3 and all(r['closed'] for r in REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.native-GELU-product.json',REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['native_GELU_product_all_actual_warm_bytes'] is True
    record = plan['native_GELU_product_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all8_full_native_and_zero_bytes_passed']
    assert admission['all32_fixed_FP64_stage_checks_passed'] and admission['minimum_fused_speedup'] > 1.5
    source = os.path.abspath(product.__file__)
    assert admission['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    for row in admission['records']:
        for field in ('result','receipt','binary'):
            assert base.sha(row[field]['path']) == row[field]['sha256']
        receipt = base.read(row['receipt']['path'])
        assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    return plan


if __name__ == '__main__':
    group2 = paired.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
