"""Full retained global attention output identity and matched forward timing."""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_local_batched_forward_probe as parent
    from . import large_sft_global_qk_batch_forward as candidate
except ImportError:
    import large_sft_local_batched_forward_probe as parent
    import large_sft_global_qk_batch_forward as candidate

base = parent.base


def run(plan,output):
    original = inspect.getsource(parent.run)
    changes = (
        ("Path(plan['diagnostic_job']),0)","Path(plan['diagnostic_job']),59)"),
        ('    assert window == 1024 and total == 32212 and kv == 16\n',
         '    assert window is None and total == 32212 and kv == 4\n'),
        ('    control = candidate.current.create(torch,enabled=True)\n',
         '    control = candidate.base.create(torch,enabled=True)\n'),
        ('    assert y0.shape == y1.shape == (1,total,32,256) and y0.dtype == y1.dtype == torch.bfloat16\n',
         '    assert y0.shape == y1.shape == (1,total,32,512) and y0.dtype == y1.dtype == torch.bfloat16\n'),
    )
    changed = original
    for before,after in changes:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    first = changed.index('    for start in range(0,total,128):\n')
    last = changed.index('    native_time = timing.timed(')
    removed = changed[first:last]
    changed = changed[:first]+'''    assert report['full_forward_BF16_bytes_equal'], 'Strict complete global forward byte gate'
    del y0,y1
'''+changed[last:]
    before = '''    assert report['all_forward_coordinates_FP64_checked'] == total*32*256
'''
    assert changed.count(before) == 1
    changed = changed.replace(before,'')
    inverse = changed.replace('''    assert report['full_forward_BF16_bytes_equal'], 'Strict complete global forward byte gate'
    del y0,y1
''',removed).replace('    publish()\n    signal.alarm(0)\n',before+'    publish()\n    signal.alarm(0)\n')
    for old,new in reversed(changes):inverse = inverse.replace(new,old)
    assert inverse == original
    namespace = {**vars(parent),'candidate':candidate,'__doc__':__doc__}
    exec(compile(changed,__file__+':full_global_forward_inverse','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
