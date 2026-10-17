"""For primary's bounded pinned-image CPU import only; never call GPU APIs."""
import argparse,importlib,json,os,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--mirage-python-path',required=True);p.add_argument('--deps-path',required=True);p.add_argument('--factory-parent-path',required=True);p.add_argument('--expected-extension',required=True);p.add_argument('--output-json',required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU import must hide every GPU')
 sys.path[:0]=[a.factory_parent_path,a.mirage_python_path,a.deps_path]
 import runtime_factory_v1
 assert 'torch' not in sys.modules,'factory import unexpectedly imported Torch'
 import torch,mirage,mirage.core,graphviz,tg4perfetto
 if torch.cuda.is_initialized():raise ValueError('CPU import unexpectedly initialized CUDA')
 if Path(mirage.core.__file__).resolve()!=Path(a.expected_extension).resolve():raise ValueError('unexpected extension')
 modules={name:str(importlib.import_module(name).__file__) for name in ['runtime_factory_v1','mirage','mirage.core','graphviz','tg4perfetto']}
 Path(a.output_json).write_text(json.dumps({'status':'CPU import passed; CUDA uninitialized','modules':modules,'torch_version':torch.__version__,'CUDA_initialized':False,'runtime_allocations':0},indent=2)+'\n')
 print(json.dumps({'status':'CPU import passed','CUDA_initialized':False}))
if __name__=='__main__':main()
