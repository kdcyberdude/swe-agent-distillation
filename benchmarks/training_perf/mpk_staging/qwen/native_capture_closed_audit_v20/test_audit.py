"""Synthetic CPU-only closure/ZIP fixtures, never native inference evidence."""
import hashlib,json,struct,sys,tempfile,unittest,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from torch_zip import read
from audit import audit,plan_check
from adapter import run
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
class Tests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(prefix='QWEN_SYNTHETIC_AUDIT_',dir=ART);self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
 def test_zip_actual_format_storage_shape_stride_payload(self):
  p=self.root/'SYNTHETIC.pt'
  payload=(b'\x80\x02}U\x01xctorch._utils\n_rebuild_tensor_v2\n((U\x07storagectorch\nFloatStorage\nU\x010U\x03cpuK\x02tQK\x00K\x01K\x02\x86K\x02K\x01\x86\x89ccollections\nOrderedDict\n)RtRs.')
  with zipfile.ZipFile(p,'w') as z:
   z.writestr('SYNTHETIC/data.pkl',payload);z.writestr('SYNTHETIC/byteorder','little');z.writestr('SYNTHETIC/data/0',struct.pack('<ff',1.,-2.))
  row=read(p)['x'];self.assertEqual(row,{'shape':[1,2],'stride':[2,1],'dtype':'torch.float32','payload':struct.pack('<ff',1.,-2.)})
  self.assertNotIn('torch',sys.modules)
 def test_float8_v3_untyped_native_storage(self):
  p=self.root/'SYNTHETIC_FP8.pt'
  data=(b'\x80\x02}U\x01xctorch._utils\n_rebuild_tensor_v3\n((U\x07storagectorch.storage\nUntypedStorage\nU\x010U\x03cpuK\x02tQK\x00K\x01K\x02\x86K\x02K\x01\x86\x89ccollections\nOrderedDict\n)Rctorch\nfloat8_e4m3fn\ntRs.')
  with zipfile.ZipFile(p,'w') as z:z.writestr('F/data.pkl',data);z.writestr('F/byteorder','little');z.writestr('F/data/0',b'\x38\xb8')
  self.assertEqual(read(p)['x']['dtype'],'torch.float8_e4m3fn')
 def test_unsafe_pickle_rejected(self):
  p=self.root/'BAD.pt'
  with zipfile.ZipFile(p,'w') as z:z.writestr('BAD/data.pkl',b'cos\nsystem\n.');z.writestr('BAD/byteorder','little')
  with self.assertRaisesRegex(ValueError,'unsafe'):read(p)
 def test_live_failed_bool_parent_stops_before_spec_or_worker(self):
  for row in ({},{'finished_utc':'SYNTHETIC','exit_code':1,'timed_out':False},{'finished_utc':'SYNTHETIC','exit_code':False,'timed_out':False}):
   p=self.root/'receipt.json';p.write_text(json.dumps(row))
   with self.assertRaises(ValueError):audit('DO_NOT_READ_SPEC','0'*64,p)
 def test_missing_variant_not_padded(self):
  plan={'query_tokens':5,'first':0,'last':5,'native_accepted_count':2,'original_state_slots':[1,2,2,3,4]}
  with self.assertRaisesRegex(ValueError,'variant'):plan_check(plan)
 def test_unclosed_adapter_zero_wait_does_not_read_worker(self):
  row=run(self.root/'ABSENT.json','DO_NOT_READ','0'*64,self.root/'out',0)
  self.assertFalse(row['passed']);self.assertFalse(row['worker_artifacts_read'])
if __name__=='__main__':unittest.main()
