"""Source-pinned native32K training, fused score pack and native MLP replay reuse."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    trainer=load(HERE/'sft_mfu_20261013/train_v3.py','sft40_trainer')
    maintained=load(HERE.parent/'small_sft_run.py','sft40_maintained')
    native_load=maintained.load
    def attention_load(path,name):
        if path.name=='small_sft_bmm_attention.py':
            module=load(HERE/'small_sft_util50_score_workspace.py',name)
            create=module.create
            module.create=lambda torch,*,enabled:create(torch,enabled=enabled,tile=2 if torch.cuda.get_device_capability()[0]==8 else 4)
            return module
        return native_load(path,name)
    maintained.load=attention_load
    trainer.local_window=lambda torch,gemma,candidate:maintained.local_window(torch,gemma,'bmm')
    original=trainer.load
    def selected(path,name):
        if path.name=='sustained_v3.py':return load(HERE/'small_sft_util50_projection_2ms_controller.py',name)
        if path.name=='baseline32k-small-sft-mlp-chunks-v1.py':
            return SimpleNamespace(binding=lambda *a,**k:nullcontext())
        if path.name=='attention_cache.py':
            module=load(HERE/'small_sft50_stream_cache.py',name)
            binding=module.binding
            module.binding=lambda torch,gemma,**kwargs:binding(torch,gemma,enabled=True,
                local_layer_count=0,max_output_bytes=2000*2**20)
            return module
        return original(path,name)
    trainer.load=selected
    trainer.main()

if __name__=='__main__':main()
