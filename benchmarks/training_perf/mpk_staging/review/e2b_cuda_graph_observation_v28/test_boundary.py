"""CPU AST and toy launch-order fixtures; never execute actual cached module."""
import ast,copy,unittest
from types import SimpleNamespace as NS
from pathlib import Path
from boundary import Target,Epoch,prepare,bind_prepared,sha,canonical
WRAPPER=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_closed_native_compile_cache_v1/cache/VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/3107544867ede750a16a38aa9ec6c88fa7e6cf7f89c5d1ced2fff95f29e9c119/inductor_cache/kn/ckn33bpuyhh57isi2x35u4xwppx4t4rrnpyq5nwqn5swk5twsli3.py')
def actual():
    source=WRAPPER.read_text();return source,Target(sha(source.encode()),1759,'triton_red_fused_add_rms_norm_0','buf3',5,1536,'s72','raw_stream0','out_ptr2')
TOY='''kernel = async_compile.triton('kernel', "def kernel(out_ptr0, rows):\\n    tl.store(out_ptr0, rows)\\n")
class Runner:
    def call(self, args):
        rows = args[0]
        args.clear()
        buf = empty_strided_cuda((rows, 1536), (1536, 1), torch.bfloat16)
        raw_stream0 = get_raw_stream(0)
        kernel.run(buf, rows, stream=raw_stream0)
        del buf
        return ('NATIVE_RETURN',)
'''
class BoundaryTests(unittest.TestCase):
    def test_actual_original335_wrapper_math_statements_and_kernel_source_preserved(self):
        source,target=actual();module,receipt=prepare(source,target)
        self.assertTrue(receipt['original_statements_bytecode_input_AST_unchanged']);self.assertTrue(receipt['copy_inserted_after_native_launch_before_del_reuse'])
        self.assertEqual(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__passive_boundary_copy__' for n in ast.walk(module)),1)
        self.assertEqual(receipt['shape'],['s72',1536])
    def test_nonmaterialized_or_wrong_argument_identity_rejects(self):
        source,t=actual()
        from dataclasses import replace
        for bad in (replace(t,argument=0),replace(t,buffer='buf0'),replace(t,source_sha256='0'*64),replace(t,written_pointer='in_ptr0')):
            with self.assertRaises(ValueError):prepare(source,bad)
    def test_bytecode_only_binding_delegates_native_once_then_observes_before_del(self):
        t=Target(sha(TOY.encode()),8,'kernel','buf',0,1536,'rows','raw_stream0','out_ptr0');module,receipt=prepare(TOY,t);events=[]
        class Kernel:
            def run(self,buf,rows,stream):events.append(('native',stream));buf['native_written']=True
        kernel=Kernel();namespace=dict(kernel=kernel,empty_strided_cuda=lambda *a:{},torch=NS(bfloat16='BF16'),get_raw_stream=lambda d:17)
        cls=next(n for n in ast.parse(TOY).body if isinstance(n,ast.ClassDef));exec(compile(ast.Module(body=[cls],type_ignores=[]),'toy_protocol_only','exec'),namespace);runner=namespace['Runner']()
        def observe(identity,source,stream,rows):self.assertTrue(source['native_written']);events.append(('copy',stream,rows))
        bound=bind_prepared(module,runner.call,observe,'toy_observer_only')
        self.assertEqual(bound([1]),('NATIVE_RETURN',));self.assertEqual(events,[('native',17),('copy',17,1)])
        self.assertIs(runner.call.__func__.__globals__['kernel'],kernel);self.assertNotIn('__passive_boundary_copy__',runner.call.__func__.__globals__)
    def test_already_warmed_binary_identity_inspection_never_autotunes(self):
        from identity import loaded_launcher_identity
        def original_native():raise AssertionError('Native function must not execute')
        instance=NS(launchers=[NS(bin=NS(asm={'cubin':b'originalnativebinary'}))],_cached_launcher=original_native,triton_meta={'signature':{'in_ptr0':'*bf16','out_ptr2':'*bf16'}},fn=original_native)
        x=loaded_launcher_identity(instance);self.assertEqual(x['CUDA_calls'],0);self.assertEqual(x['native_cubin_sha256'],sha(b'originalnativebinary'))
        instance._cached_launcher=None
        with self.assertRaises(ValueError):loaded_launcher_identity(instance)
    def test_native_request_epoch_and_actual_B1_not_padded_rows(self):
        Epoch('r','cache1','decode',6,1,328,328).validate()
        with self.assertRaises(ValueError):Epoch('r','cache1','decode',6,6,328,333).validate()
        with self.assertRaises(ValueError):Epoch('r','','prefill',328,328,0,327).validate()
        with self.assertRaises(ValueError):Epoch('r','cache1','decode',1,1,32768,32768).validate()
if __name__=='__main__':unittest.main()
