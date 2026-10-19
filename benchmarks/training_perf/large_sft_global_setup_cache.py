"""Retain immutable attention source text/code within one worker lifetime.

Cache only the thirteen zero-argument source generators observed in provider
setup. Every create/exec still gets its original fresh namespace and states.
The upstream source recipe also gets a fresh binding-module namespace from
unchanged source code. No tensors, frames or statistics are cached. Source
files are pinned and must remain immutable throughout the worker lifetime.
"""
from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
import __future__
import builtins
import inspect
from pathlib import Path
import sys
from types import ModuleType

MODULES=(
    'large_sft_local_batched_forward','large_sft_batched_fused_attention',
    'large_sft_local_launch_tuned','large_sft_joined_pack256_attention',
    'large_sft_joined_pack_attention','large_sft_joined_attention',
    'large_sft_native_delta_attention','large_sft_persistent_score_delta_run',
    'large_sft_global_token_forward','large_sft_native_backward_pack_attention',
    'large_sft_score_delta_attention','large_sft_local_qk_batch','large_sft_native_kv_attention',
)
CODE_MODULES=(*MODULES,'large_sft_native_pack_forward','large_sft_native_pack_attention',
    'large_sft_native_softmax_attention','large_sft_global_native_pack_layer',
    'large_sft_global_token_stream','large_sft_fused_local_vjp','large_sft_native_pack_fusion_attention')
FUTURE_FLAGS=0
for _name in __future__.all_feature_names:FUTURE_FLAGS|=getattr(__future__,_name).compiler_flag


def modules():
    return [import_module('.'+name,__package__) if __package__ else import_module(name) for name in MODULES]


def native_module():
    name='large_sft_native_pack_forward'
    return import_module('.'+name,__package__) if __package__ else import_module(name)


SEAM=(
    "    spec=importlib.util.spec_from_file_location('native_pack_upstream',NATIVE)\n"
    '    provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)\n'
    '    core,pointwise,binding=provider.sources()\n',
    '    core,pointwise,binding=_setup_sources()\n',
)


def create_source():
    original=inspect.getsource(native_module().create)
    before,after=SEAM;assert original.count(before)==1 and after not in original
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


@contextmanager
def binding():
    installed=[];native=native_module();original_create=native.create
    assert not hasattr(native,'_setup_sources')
    rendered=create_source()
    @lru_cache(maxsize=128)
    def code(source,filename,mode,flags):
        return builtins.compile(source,filename,mode,flags=flags,dont_inherit=True)
    def compile_source(source,filename,mode):
        assert type(source) in (str,bytes) and mode=='exec'
        flags=sys._getframe(1).f_code.co_flags&FUTURE_FLAGS
        return code(source,filename,mode,flags)
    code_scopes=[]
    def install_code(namespace):
        if any(namespace is row for row in code_scopes):return
        assert 'compile' not in namespace,'Private compile binding already installed'
        namespace['compile']=compile_source;code_scopes.append(namespace)
    @lru_cache(maxsize=1)
    def frozen_sources():
        spec=native.importlib.util.spec_from_file_location('native_pack_upstream',native.NATIVE)
        provider=native.importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
        core,pointwise,module=provider.sources()
        assert type(core) is type(pointwise) is str
        code=compile(Path(module.__file__).read_text(),module.__file__,'exec')
        return core,pointwise,code,module.__name__,module.__file__
    def sources():
        core,pointwise,code,name,filename=frozen_sources()
        module=ModuleType(name);module.__file__=filename
        install_code(module.__dict__)
        exec(code,module.__dict__)
        return core,pointwise,module
    scope={**vars(native),'_setup_sources':sources}
    exec(compile(rendered,native.__file__+':cached_immutable_sources','exec'),scope)
    replacement=scope['create']
    report=dict(closed=False,immutable_source_and_code_only=True,fresh_binding_namespaces=True,modules=[])
    try:
        native._setup_sources=sources;native.create=replacement
        for module in modules():
            original=module.source
            assert not hasattr(original,'cache_info'),'Source cache already installed'
            cached=lru_cache(maxsize=1)(original)
            module.source=cached;installed.append((module,original,cached))
        for name in CODE_MODULES:
            module=import_module('.'+name,__package__) if __package__ else import_module(name)
            install_code(vars(module))
            for value in tuple(vars(module).values()):
                if inspect.isfunction(value) and 'compile' in value.__code__.co_names:install_code(value.__globals__)
        yield report
    finally:
        assert native.create is replacement and native._setup_sources is sources
        native.create=original_create;del native._setup_sources
        info=frozen_sources.cache_info()
        report['upstream_sources']=dict(hits=info.hits,misses=info.misses,entries=info.currsize,max_entries=info.maxsize)
        frozen_sources.cache_clear()
        info=code.cache_info()
        report['compiled_code']=dict(hits=info.hits,misses=info.misses,entries=info.currsize,max_entries=info.maxsize)
        for namespace in reversed(code_scopes):
            assert namespace['compile'] is compile_source
            del namespace['compile']
        code.cache_clear()
        for module,original,cached in reversed(installed):
            assert module.source is cached
            info=cached.cache_info()
            report['modules'].append(dict(module=module.__name__,hits=info.hits,misses=info.misses,
                entries=info.currsize,max_entries=info.maxsize))
            module.source=original;cached.cache_clear()
        report['modules'].reverse();report['closed']=True
