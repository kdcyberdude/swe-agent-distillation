"""Supply module bindings as well as locals to the native chain observer.

The first diagnostic stopped before any decoder call because its observer
received locals without the shared norm/weight modules. Original sources,
failed receipt and every mathematical/byte assertion stay intact.
"""
import argparse
import builtins
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_pipeline_operand_chain as parent
except ImportError:
    import large_sft_pipeline_operand_chain as parent

base=parent.base


def compile_chain(source,filename,mode):
    def final(source,filename,mode):
        old='_native_chain(locals())';new='_native_chain({**globals(),**locals()})'
        assert source.count(old)==1 and new not in source
        changed=source.replace(old,new,1);assert changed.replace(new,old,1)==source
        return builtins.compile(changed,filename,mode)
    compiler=FunctionType(parent.compile_chain.__code__,{**vars(parent),
        'builtins':SimpleNamespace(compile=final)},'compile_chain')
    return compiler(source,filename,mode)


run=FunctionType(parent.run.__code__,{**vars(parent),'compile_chain':compile_chain,'__file__':__file__},'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
