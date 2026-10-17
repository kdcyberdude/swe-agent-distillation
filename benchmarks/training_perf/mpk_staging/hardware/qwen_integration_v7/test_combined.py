"""Source/compile-command contracts, never Torch/CUDA or generated execution."""
import ast,hashlib,re,unittest
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).parent;PATCHED=HERE/'patched'
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source')
class Combined(unittest.TestCase):
 def test_existing_task_ids_preserved_and_new_unique(self):
  parse=lambda p:dict(re.findall(r'\b(TASK_\w+)\s*=\s*(\d+)',p.read_text()))
  old=parse(BASE/'include/mirage/persistent_kernel/runtime_header.h');new=parse(PATCHED/'include/mirage/persistent_kernel/runtime_header.h')
  for name,value in old.items():self.assertEqual(new[name],value)
  self.assertEqual([n for n,v in new.items() if v=='128'],['TASK_QWEN_ORIGINAL_FP8_N64'])
  self.assertEqual([n for n,v in new.items() if v=='129'],['TASK_QWEN_ORIGINAL_GDN_MTP5'])
 def test_existing_python_methods_identical(self):
  def methods(path):
   cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel')
   return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef)}
  name='python/mirage/mpk/persistent_kernel.py';old=methods(BASE/name);new=methods(PATCHED/name)
  for name,body in old.items():self.assertEqual(new[name],body)
  self.assertEqual(set(new)-set(old),{'qwen_original_fp8_n64_layer','qwen_original_gdn_mtp5_layer'})
 def test_conditional_flags_do_not_change_other_models(self):
  tree=ast.parse((PATCHED/'python/mirage/mpk/persistent_kernel.py').read_text())
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_compile_command')
  blocks=[n for n in fn.body if isinstance(n,ast.If) and '_qwen_original_' in ast.unparse(n.test)]
  self.assertEqual(len(blocks),2)
  code=compile(ast.fix_missing_locations(ast.Module(body=blocks,type_ignores=[])),'actual conditional flag AST','exec')
  for fp8,gdn in ((False,False),(True,False),(False,True),(True,True)):
   scope={'mpk':SimpleNamespace(_qwen_original_fp8_n64=fp8,_qwen_original_gdn_mtp5=gdn),'flags':['-O3','-use_fast_math','--use_fast_math']};exec(code,scope)
   self.assertEqual('-use_fast_math' in scope['flags'],not(fp8 or gdn))
   self.assertEqual('-DMPK_QWEN_ORIGINAL_FP8_N64' in scope['flags'],fp8)
   self.assertEqual('-DMPK_QWEN_ORIGINAL_GDN_MTP5' in scope['flags'],gdn)
 def test_original_device_bytes_unchanged(self):
  qwen=HERE.parents[1]/'qwen'
  for out,source in [('qwen_original_fp8.cuh','device_v5_fp8/qwen_original_fp8.cuh'),('qwen_original_gdn.cuh','device_v6_gdn_scratch/original_gdn_scratch.cuh')]:
   self.assertEqual((PATCHED/'include/mirage/persistent_kernel/tasks/ampere'/out).read_bytes(),(qwen/source).read_bytes())
 def test_existing_cpp_guards_and_interfaces_preserved(self):
  text=(PATCHED/'src/kernel/task_register.cc').read_text();self.assertEqual(text.count('#include <stdexcept>'),1)
  for task in ['register_gemma4_attention_task','register_gemma4_owner_task','register_gemma4_primitive_task','register_gemma4_elementwise_task','register_gemma31b_original_qat_tile_task']:
   self.assertTrue(task in text,task)
  headers=(PATCHED/'include/mirage/persistent_kernel/tasks/ampere/task_header.cuh').read_text()
  for flag,header in [('MPK_QWEN_ORIGINAL_FP8_N64','qwen_original_fp8.cuh'),('MPK_QWEN_ORIGINAL_GDN_MTP5','qwen_original_gdn.cuh')]:self.assertIn('#ifdef '+flag+'\n#include "'+header+'"\n#endif',headers)
if __name__=='__main__':unittest.main()
