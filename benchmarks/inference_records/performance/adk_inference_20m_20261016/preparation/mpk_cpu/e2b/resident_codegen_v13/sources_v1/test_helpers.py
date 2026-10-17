import importlib.util,json,sys,types,unittest
from pathlib import Path
base=Path(__file__).parent
sys.path.insert(0,str(base));from audit_graph import audit,EXPECTED
from compile_commands import commands
class Tests(unittest.TestCase):
    def test_old_native_graph_rejects_missing_greedy(self):
        p=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/CPU_image_checks_v1/generated_full_e2b_v1/full_e2b_task_graph.json')
        with self.assertRaisesRegex(ValueError,'counts'):audit(json.loads(p.read_text()))
    def test_actual_ast_commands(self):
        p=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v6/source/python/mirage/mpk/persistent_kernel.py')
        common=dict(cc='/usr/local/cuda/bin/nvcc',file_name='/tmp/resident.cu',py_include_dir='/usr/include/python3.12',mirage_home_path='/stage',mirage_inc_path='/stage/include',mirage_deps_path='/stage/deps',nvshmem_inc_path=None,nvshmem_lib_path=None,mpi_inc_path=None,mpi_lib_path=None,py_so_path='/tmp/resident.so',profiling=False,use_nvshmem=False,num_workers=96,num_local_schedulers=4,num_remote_schedulers=0,use_cutlass_kernel=True,test_mode=False)
        settings={'cxx_standard':'-std=c++20','runtime':dict(mode='onepass',_e2b_resident_greedy=True,max_num_batched_requests=1,max_num_batched_tokens=1,max_tokens_per_request=1,max_num_pages=1024,max_seq_length=32768,kv_groups=[{}],meta_tensors={}), 'compiler':common}
        result=commands(p,settings)
        self.assertFalse(result['executed']);self.assertIn('-arch=sm_120',result['commands']['120'])
        settings['compiler']['profiling']=True
        with self.assertRaisesRegex(ValueError,'forbidden'):commands(p,settings)
    def test_tripwire_and_metadata_only(self):
        s=(base/'prepare_graph.py').read_text()
        self.assertIn("setattr(torch.cuda,name,prohibited)",s)
        self.assertIn("r.__finalized__=True",s)
        self.assertNotIn('torch.load(',s);self.assertNotIn('runtime(default_stream',s)
        self.assertIn("r.gemma4_greedy_layer(result['logits']",s)
if __name__=='__main__':unittest.main()
