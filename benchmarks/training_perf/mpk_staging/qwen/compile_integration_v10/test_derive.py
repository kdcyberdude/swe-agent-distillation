import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from derive import derive,config
class ActualQwenCommandTests(unittest.TestCase):
    def command(self,cc=120,settings=None):return derive(Path('/symbolic/qwen.cu'),Path('/symbolic/qwen.so'),'/image/torch/__init__.py',config(cc) if settings is None else settings,SimpleNamespace(run=lambda *a,**kw:SimpleNamespace(returncode=0)),'/image/include')
    def test_both_actual_native_target_commands_and_guards(self):
        for cc in (89,120):
            cmd=self.command(cc)
            for flag in [f'-arch=sm_{cc}','-DMAX_WORKER_PER_SCHEDULER=2','-DMIRAGE_USE_CUTLASS_KERNEL=0','-DMPK_QWEN_ORIGINAL_FP8_N64','-DMPK_QWEN_ORIGINAL_GDN_MTP5','-DMODE_ONEPASS','-DMPK_ENABLE_PROFILING']:self.assertIn(flag,cmd)
            for flag in ['-use_fast_math','-DMPK_GEMMA31B_ORIGINAL_QAT_TILE','-DUSE_NVSHMEM']:self.assertNotIn(flag,cmd)
            self.assertNotIn('torch',sys.modules)
    def test_changed_runtime_configuration_rejected(self):
        for key,value in [('workers',64),('local',8),('remote',1),('cutlass',True),('qat',True),('fp8',False),('gdn',False),('target',100),('max_seq_length',65536)]:
            changed=config();changed[key]=value
            with self.assertRaises(ValueError,msg=key):self.command(settings=changed)
if __name__=='__main__':unittest.main()
