"""CPU source/semantic fixtures only; no compiled scheduling/inference claim."""
import ast,json,math
from pathlib import Path
from types import SimpleNamespace
import unittest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]

def tiled_argmax_fixture(values):
    if any(not math.isfinite(v) for v in values):raise ValueError('finite original logits gate')
    partial=[max(((v,-i) for i,v in enumerate(values[start:start+1024],start)),default=(-math.inf,0)) for start in range(0,len(values),1024)]
    return -max(partial)[1]
def expected_device_frames(tokens,prompt,cap):
    result=[]
    for i,token in enumerate(tokens):
        if i>=min(cap,32768-prompt):break
        result.append((i,prompt+i,token))
        if token in (1,106,50):break
    return result
class Resident(unittest.TestCase):
    def test_argmax_lowest_ties_across_tiles_and_signed_zero(self):
        values=[-4.]*262144;values[1023]=values[1024]=values[-1]=1.5
        self.assertEqual(tiled_argmax_fixture(values),1023)
        self.assertEqual(tiled_argmax_fixture([-0.,0.,-1.]),0)
    def test_exact_native_tie_rule_source(self):
        p=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/ATen/native/SharedReduceOps.h'
        self.assertIn('return (a == b) ? idx_a < idx_b : (a > b);',p.read_text())
        self.assertIn('return value>best || (value==best && index<best_index);',(HERE/'gemma4_greedy.cuh').read_text())
        with self.assertRaises(ValueError):tiled_argmax_fixture([float('nan')])
    def test_all_eos_and_prefill_first_token_count(self):
        for token in (1,106,50):self.assertEqual(expected_device_frames([token,7],20000,512),[(0,20000,token)])
        frames=expected_device_frames([7]*512,26000,512)
        self.assertEqual((len(frames),frames[-1]),(512,(511,26511,7)))
        self.assertEqual(len(frames)-1,511) # native prefill already sampled token0
    def test_remaining_context_never_consumes_final_sample(self):
        frames=expected_device_frames([7]*512,32760,512)
        self.assertEqual((len(frames),frames[-1][1]),(8,32767))
        self.assertEqual(expected_device_frames([7],32767,512),[(0,32767,7)])
    def test_current_and_next_are_separate_and_END_publishes(self):
        control=(HERE/'resident_control.cuh').read_text();source=(HERE/'patched/include/mirage/persistent_kernel/persistent_kernel.cuh').read_text()
        self.assertIn('token=*config.e2b_next_token;',control)
        self.assertLess(control.index('*config.e2b_current_token=token;'),control.index('__threadfence();'))
        self.assertIn('if(end_producers!=1) abort();',source)
        self.assertIn('if(task.task_type!=TASK_GEMMA4_GREEDY_FINAL) abort();',source)
        self.assertIn('atom_add_release_gpu_u64(',source)
        self.assertIn('ld_acquire_gpu_u64(',source)
    def test_legacy_profile_fails_closed_and_64bit_trace_is_bounded(self):
        control=(HERE/'resident_control.cuh').read_text()
        self.assertIn('defined(MPK_ENABLE_PROFILING)',control)
        self.assertIn('#error',control);self.assertIn('mov.u64 %0, %globaltimer;',control)
        self.assertIn('iteration>511',control);self.assertIn('cap>512',control)
    def test_invalid_compile_configuration_rejects_before_codegen(self):
        tree=ast.parse((HERE/'patched/python/mirage/mpk/persistent_kernel.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='compile');fn.decorator_list=[]
        ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(HERE),'exec'),ns)
        runtime=SimpleNamespace(_is_compiled=False,mode='onepass',world_size=1,target_cc=120,use_nvshmem=False,profiler_tensor=object(),spec_decode_config=None,max_num_batched_requests=1,max_num_batched_tokens=1,max_seq_length=32768)
        with self.assertRaisesRegex(ValueError,'no legacy profiler'):ns['compile'](runtime,resident_greedy=True)
    def test_second_resident_launch_rejects_before_device_access(self):
        tree=ast.parse((HERE/'patched/python/mirage/mpk/persistent_kernel.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
        ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(HERE),'exec'),ns)
        runtime=SimpleNamespace(_e2b_resident_greedy=True,_e2b_resident_started=True,__finalized__=False)
        with self.assertRaisesRegex(RuntimeError,'single-request'):ns['__call__'](runtime)
    def test_one_real_runtime_launch_in_generation_source(self):
        source=(HERE/'model_decode.py').read_text();tree=ast.parse(source)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='runtime']
        self.assertEqual(len(calls),1)
        self.assertNotIn('torch.argmax',source);self.assertNotIn('generate_greedy',source)
if __name__=='__main__':unittest.main()
