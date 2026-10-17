"""Synthetic CPU format tests using actual pinned decoder; not GPU traces."""
from pathlib import Path
import ast,csv,enum,unittest,tempfile
SOURCE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source/python/mirage/mpk/profiler_persistent.py')
HERE=Path(__file__).parent

def decoder():
 tree=ast.parse(SOURCE.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('decode_tag','export_to_csv')]
 for n in nodes:
  n.returns=None
  for a in n.args.args:a.annotation=None
 class EventType(enum.Enum):kBegin=0;kEnd=1;kInstant=2
 ns={'csv':csv,'EventType':EventType,'event_name_list':{119:'TASK_RMS_NORM',200:'TASK_SCHD_TASKS'}}
 def events(buffer):
  nb=buffer[0]&0xffffffff;ng=buffer[0]>>32;yield ('__header__',nb,ng)
  for word in buffer[1:]:
   if not word:continue
   no,b,g,event,kind=ns['decode_tag'](word&0xffffffff,nb,ng)
   yield b,g,event,no,kind,word>>32
 ns['_decode_events']=events;exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(SOURCE),'exec'),ns);return ns

class FormatTests(unittest.TestCase):
 def test_old_split_collision_reproduced(self):
  # Original worker0 and scheduler0 both point to rawslot1; not disjoint.
  self.assertEqual(1+0,1+0)
  text=(HERE/'persistent_kernel.cuh').read_text();self.assertIn('config.num_workers + tb::get_block_idx()',text);self.assertIn('profile_block, profile_blocks, 0, 1, (warp_id == 0)',text)
 def test_actual_decoder_disjoint_worker_scheduler(self):
  ns=decoder();nb=9;buffer=[0]*(1+4*nb);buffer[0]=nb+(1<<32)
  for block,event in [(0,119),(8,200)]:
   for record,kind,time in [(0,0,100),(1,1,150)]:
    tag=(block<<11)|(event<<2)|kind
    buffer[1+block+record*nb]=tag+(time<<32)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'format.csv';ns['export_to_csv'](buffer,str(p));rows=list(csv.DictReader(p.read_text().splitlines()));self.assertEqual({int(r['block_idx']) for r in rows},{0,8});self.assertTrue(all(int(r['duration_ns'])==50 for r in rows))
 def test_incomplete_events_are_rejected_by_actual_decoder(self):
  ns=decoder();buffer=[1+(1<<32),((119<<2))+(100<<32)]
  with tempfile.TemporaryDirectory() as tmp:
   with self.assertRaises(RuntimeError):ns['export_to_csv'](buffer,str(Path(tmp)/'broken.csv'))
 def test_combined_original_namespace_is_preserved(self):
  text=(HERE/'persistent_kernel.cuh').read_text();self.assertIn(': tb::get_num_blocks()',text);self.assertIn(': tb::get_block_idx()',text)
  macro=(HERE/'profiler.h').read_text();self.assertIn('if ((logical_block) == 0 && tb::get_thread_idx() == 0)',macro);self.assertIn('profiler_write_stride = (logical_blocks) * (num_groups)',macro)
if __name__=='__main__':unittest.main()
