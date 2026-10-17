"""Same native delta byte gate, including unaligned natural-document tails."""
import inspect

try:
    from . import large_sft_native_delta_probe as parent
except ImportError:
    import large_sft_native_delta_probe as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    before = 'for end in (1024,12288,16384,32212):'
    after = 'for end in (32101,32142,32157,32212):'
    assert source.count(before) == 1
    source = source.replace(before,after,1)
    assert source.replace(after,before,1) == inspect.getsource(parent.main)
    namespace = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':main','exec'),namespace)
    namespace['main']()
