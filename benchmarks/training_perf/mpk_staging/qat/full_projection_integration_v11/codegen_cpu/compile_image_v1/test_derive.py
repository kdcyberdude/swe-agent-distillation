import copy,unittest
from types import SimpleNamespace
from derive import derive,config
class Process:
    @staticmethod
    def run(*a,**k):return SimpleNamespace(returncode=0,stdout='nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.0, V13.0.88',stderr='')
class CompilerContract(unittest.TestCase):
    def test_exact_native_flags_and_geometry_both_arches(self):
        for cc in (89,120):
            c=derive('/tmp/symbolic.cu','/tmp/symbolic.so','/usr/local/lib/python3.12/dist-packages/torch/__init__.py',config(cc),Process,'/usr/local/include/python3.12')
            self.assertIn(f'-arch=sm_{cc}',c);self.assertIn('--expt-relaxed-constexpr',c)
            self.assertIn('-DMAX_WORKER_PER_SCHEDULER=2',c)
            self.assertIn('-I/usr/local/lib/python3.12/dist-packages/torch/include',c)
            self.assertNotIn('-use_fast_math',c);self.assertNotIn('--use_fast_math',c)
    def test_changed_runtime_configuration_rejects(self):
        for key,value in dict(workers=64,local=2,remote=1,cutlass=True,mode='online',max_seq_length=65536,qat_tile=True,qat_projection=False,ordered_reducer=False).items():
            s=config();s[key]=value
            with self.assertRaises(ValueError):derive('/tmp/x.cu','/tmp/x.so','/tmp/torch/__init__.py',s,Process)
if __name__=='__main__':unittest.main()
