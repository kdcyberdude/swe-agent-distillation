"""Real CPU Torch tensor attachments + actual MPK codegen, no CUDA execution."""
import argparse
import json
from pathlib import Path
import re
import sys
import unittest
p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.stage/'python'))
import torch

def forbidden(*args,**kwargs):raise RuntimeError('CPU-only actual binding test attempted CUDA access')
for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):
    setattr(torch.cuda,name,forbidden)
import mirage
from mirage.mpk.persistent_kernel import PersistentKernel
if not Path(mirage.__file__).resolve().is_relative_to(a.stage.resolve()):raise RuntimeError('wrong stage import')

class ExternalNames(unittest.TestCase):
    def runtime(self):
        r=PersistentKernel.__new__(PersistentKernel);r.__finalized__=True;r._is_compiled=False
        r.target_cc=89;r._model_tensors={};r._torch_tensor_refs=[]
        r.kn_graph=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True));return r
    def graph(self,r):return json.dumps(r.kn_graph.cygraph.get_graph_structure(),sort_keys=True)
    def test_actual_dotted_names_generate_valid_lookup_identifiers(self):
        r=self.runtime()
        x=torch.ones((1,256),dtype=torch.bfloat16,device='cpu')
        w=torch.ones((256,),dtype=torch.bfloat16,device='cpu')
        out=torch.empty_like(x)
        dx=r.attach_input(x,'model.hidden');dw=r.attach_input(w,'layers.0.norm.weight');dy=r.attach_input(out,'output.logits')
        r.gemma4_rmsnorm_layer(dx,dw,dy)
        result=r.kn_graph.generate_task_graph(1,0)
        keys=set(re.findall(r'model_tensors\.at\("([^"\n]+)"\)',result['cuda_code']))
        self.assertEqual(keys,set(r._model_tensors))
        self.assertEqual(keys,{'model_hidden','layers_0_norm_weight','output_logits'})
        self.assertTrue(all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',k) for k in keys))
        self.assertEqual(len(r._torch_tensor_refs),3)
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/'external_norm.cu').write_text(result['cuda_code'])
        (a.output/'external_norm_task_graph.json').write_text(result['json_file'])
    def test_bad_name_rejected_before_actual_graph_mutation(self):
        r=self.runtime();x=torch.ones((1,256),dtype=torch.bfloat16,device='cpu')
        for name in (None,'','9bad','bad-name','λ','class','namespace'):
            before=self.graph(r)
            with self.assertRaises(ValueError):r.attach_input(x,name)
            self.assertEqual(self.graph(r),before);self.assertEqual(r._model_tensors,{})
            self.assertEqual(r._torch_tensor_refs,[])
    def test_canonical_collision_before_actual_graph_mutation(self):
        r=self.runtime();x=torch.ones((1,256),dtype=torch.bfloat16,device='cpu')
        r.attach_input(x,'a.b');before=self.graph(r)
        for name in ('a_b','a.b'):
            with self.assertRaisesRegex(ValueError,'already bound'):r.attach_input(x,name)
            self.assertEqual(self.graph(r),before)
            self.assertEqual(set(r._model_tensors),{'a_b'});self.assertEqual(len(r._torch_tensor_refs),1)

suite=unittest.defaultTestLoader.loadTestsFromTestCase(ExternalNames)
r=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps({'tests':r.testsRun,'success':r.wasSuccessful(),'scope':'real CPU attachment/metadata/codegen only; no model/GPU'},indent=2))
raise SystemExit(0 if r.wasSuccessful() else 1)
