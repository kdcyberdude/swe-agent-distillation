import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from derive import derive,config
class NativeCommandTests(unittest.TestCase):
    def command(self,settings=None):
        process=SimpleNamespace(run=lambda *args,**kwargs:SimpleNamespace(returncode=0))
        return derive(Path('/symbolic/qat.cu'),Path('/symbolic/qat.so'),'/image/torch/__init__.py',settings,process,'/image/python/include')
    def test_exact_native_geometry_QAT_precision_flags(self):
        c=self.command();self.assertIn('-DMAX_WORKER_PER_SCHEDULER=2',c);self.assertNotIn('-DMAX_WORKER_PER_SCHEDULER=17',c)
        for f in ['-DMIRAGE_USE_CUTLASS_KERNEL=0','-DMPK_GEMMA31B_ORIGINAL_QAT_TILE','-I/image/torch/include','-arch=sm_120','-DMODE_ONEPASS','-DMPK_MAX_NUM_BATCHED_REQUESTS=1','-DMPK_MAX_NUM_BATCHED_TOKENS=1','-DMPK_MAX_TOKENS_PER_REQUEST=1','-DMPK_MAX_SEQ_LENGTH=32768']:self.assertIn(f,c)
        self.assertNotIn('-use_fast_math',c);self.assertNotIn('torch',sys.modules)
    def test_actual_configuration_changes_are_rejected(self):
        for key,value in [('workers',64),('local',8),('remote',1),('cutlass',True),('qat',False),('target',89),('max_seq_length',65536)]:
            changed=config();changed[key]=value
            with self.assertRaises(ValueError,msg=key):self.command(changed)
    def test_no_speculation_or_nvshmem_substitution(self):
        c=self.command();self.assertNotIn('-DMPK_SPEC_DECODE',c);self.assertNotIn('-DUSE_NVSHMEM',c);self.assertIn('-rdc=false',c)
if __name__=='__main__':unittest.main()
