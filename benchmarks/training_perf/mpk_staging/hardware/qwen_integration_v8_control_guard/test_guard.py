"""Logical translation of actual C++ guard plus original CPU control contract.

No device callback, Torch, compiler, inference executor or CUDA is invoked.
"""
import ast,importlib.util,itertools,re,unittest
from pathlib import Path
HERE=Path(__file__).parent
binding_path=HERE.parents[1]/'qwen/device_v8_gdn_registration/binding.py'
spec=importlib.util.spec_from_file_location('original_control_binding',binding_path);binding=importlib.util.module_from_spec(spec);spec.loader.exec_module(binding)
text=(HERE/'qwen_control_guard.cuh').read_text()
expression=text.split('return ',1)[1].split(';',1)[0].replace('&&',' and ')
code=compile(ast.parse('('+expression+')',mode='eval'),'actual C++ control predicate translated to Python','eval')
def device_predicate(c,slots):return eval(code,{'__builtins__':{}},{'c':c,'slots':slots})
class Guard(unittest.TestCase):
 def test_all_native_valid_compact_controls_including_duplicates(self):
  cases=0
  for capacity in range(2,7):
   for slots in itertools.product(range(1,capacity),repeat=5):
    for accepted in range(1,6):
     plan={'compact_state_slots':list(slots),'native_accepted_count':accepted,'compact_slot_count':capacity,'compact_source_slot':slots[accepted-1]}
     control=binding.control_values(plan);self.assertTrue(device_predicate(control,capacity));self.assertEqual(control[2+accepted],plan['compact_source_slot']);cases+=1
  self.assertEqual(cases,22125)
 def test_each_invalid_field_rejected(self):
  valid=[0,5,3,1,2,1,2,1]
  for field,values in [(0,[-1,1]),(1,[-1,0,4,6]),(2,[-1,0,6])]+[(i,[-1,0,3,2147483647]) for i in range(3,8)]:
   for value in values:
    c=valid.copy();c[field]=value;self.assertFalse(device_predicate(c,3),(field,value))
  for capacity in [-1,0,1,7,2147483647]:self.assertFalse(device_predicate(valid,capacity))
 def test_snapshot_and_uniform_barriers_before_state_callback(self):
  self.assertEqual(text.count('__syncthreads();'),2);self.assertNotIn('assert(',text.replace('static_assert(',''));self.assertIn('if(shared_control[8]==0)',text)
  body=(HERE/'patched/src/kernel/task_register.cc').read_text().split('int TaskRegister::register_qwen_original_gdn_mtp5_task',1)[1].split('// Raw-byte views',1)[0]
  self.assertLess(body.index('qwen_gdn_control_v8::guard<'),body.index('for(int head=0;head<48'))
  self.assertIn('validated_control+3,validated_control,validated_control+2',body)
  self.assertNotIn('static_cast<int const*>(task_desc->input_ptrs[5])+3',body)
 def test_original_arithmetic_headers_unchanged(self):
  old=HERE.parent/'qwen_integration_v7/patched/include/mirage/persistent_kernel/tasks/ampere';new=HERE/'patched/include/mirage/persistent_kernel/tasks/ampere'
  for name in ['qwen_original_gdn.cuh','qwen_original_fp8.cuh']:self.assertEqual((old/name).read_bytes(),(new/name).read_bytes())
if __name__=='__main__':unittest.main()
