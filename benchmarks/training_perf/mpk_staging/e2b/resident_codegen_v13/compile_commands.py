"""Extract the actual pinned serving compiler builder, without importing it.

Explicit paths/settings come from an admitted image configuration. This helper
only writes argv; the primary owns compilation/container execution.
"""
import argparse,ast,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace

def commands(source,settings):
    text=source.read_text();tree=ast.parse(text)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_compile_command')
    namespace={'os':os,'_detect_cxx_standard':lambda:settings['cxx_standard'],
               '_spec_decode_enabled':lambda runtime:False}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace)
    runtime=SimpleNamespace(**settings['runtime'])
    if runtime.mode!='onepass' or runtime.max_num_batched_requests!=1 or runtime.max_seq_length!=32768 or not runtime._e2b_resident_greedy:
        raise ValueError('explicit B1/32K/ONEPASS/resident settings required')
    if settings['compiler']['profiling'] or settings['compiler']['use_nvshmem'] or settings['compiler']['test_mode']:
        raise ValueError('resident profiling/NVSHMEM/test mode forbidden')
    result={}
    for target in (89,120):
        argv=namespace['get_compile_command'](mpk=runtime,target_cc=target,**settings['compiler'])
        if '-DMPK_E2B_RESIDENT_GREEDY' not in argv or '-DMODE_ONEPASS' not in argv or '-DMPK_ENABLE_PROFILING' in argv or f'-arch=sm_{target}' not in argv:
            raise ValueError('actual source failed resident compiler contract')
        result[str(target)]=argv
    return {'source_sha256':hashlib.sha256(text.encode()).hexdigest(),'function_ast_sha256':hashlib.sha256(ast.dump(fn).encode()).hexdigest(),'commands':result,'executed':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--settings',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(commands(a.source,json.loads(a.settings.read_text())),indent=2)+'\n')
