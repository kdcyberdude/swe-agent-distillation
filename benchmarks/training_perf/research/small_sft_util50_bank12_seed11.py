"""Matched seed11 pilot for the unchanged BF16/F32 balanced SFT implementation."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_bank12_run.py').read_text()
before='        return module\n'
after='''        if path.name=='sft.py':
            from types import FunctionType
            code=module.main.__code__
            assert sum(type(v)is int and v==7 for v in code.co_consts)==1
            constants=tuple(11 if type(v)is int and v==7 else v for v in code.co_consts)
            changed=code.replace(co_consts=constants)
            assert changed.replace(co_consts=code.co_consts)==code
            module.main=FunctionType(changed,module.__dict__,'main_seed11')
        return module
'''
assert source.count(before)==1;source=source.replace(before,after)
exec(compile(source,__file__,'exec'))
