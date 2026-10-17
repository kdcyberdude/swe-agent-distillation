import ast,json,struct,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from native_plan import plan,configuration,require_current_MPK_support,NATIVE
from contracts import addresses,marlin_word_nibble
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE.parent))
from representation import pack8,unpack8,marlin_group32_scale_permutation
class NativeFullQATTests(unittest.TestCase):
    def test_original_offset8_pack_boundaries_and_scale_addresses(self):
        self.assertEqual(unpack8(0),(-8,)*8);self.assertEqual(unpack8(-1),(7,)*8)
        self.assertEqual(unpack8(pack8([-8,-7,-1,0,1,2,6,7])),(-8,-7,-1,0,1,2,6,7))
        for K in (5376,21504):
            N=5376;a=addresses(N,K,N-1,K-1)
            self.assertEqual(a['packed_I32_byte_offset']+4,N*K//2)
            self.assertEqual(a['original_BF16_scale_byte_offset']+2,N*K//16)
            self.assertEqual(addresses(N,K,0,31)['original_BF16_scale_byte_offset'],0)
            self.assertEqual(addresses(N,K,0,32)['original_BF16_scale_byte_offset'],2)
    def test_original_scale_transpose_group64_permutation_not_new_scales(self):
        original=[[0x3f00+n*2+g for g in range(2)] for n in range(64)]
        result,shape=marlin_group32_scale_permutation(original)
        flat=[original[n][g] for g in range(2) for n in range(64)];perm=[i+8*j for i in range(8) for j in range(8)]
        self.assertEqual(shape,(2,64));self.assertEqual(result,tuple(flat[block+i] for block in (0,64) for i in perm))
    def test_native_repack_permutation_is_bijective_and_keeps_offset8_nibbles(self):
        mapping=[marlin_word_nibble(64,16,n,k) for n in range(64) for k in range(16)]
        self.assertEqual(set(mapping),{(word,nibble) for word in range(128) for nibble in range(8)})
        self.assertEqual(len(mapping),1024)
        for N,K in [(5376,21504),(43008,5376)]:
            word,nibble=marlin_word_nibble(N,K,N-1,K-1)
            self.assertLess(word,N*K//8);self.assertIn(nibble,range(8))
        self.assertIn('int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};',(NATIVE/'gptq_marlin_repack.cu').read_text())
    def test_full_model_graph_connects_all240_logical_projections(self):
        source=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qat/model_graph_v6/semantic_DAG.json')
        graph=json.loads(source.read_text());projections=[n for n in graph['nodes'] if n['op']=='original_qat_projection']
        self.assertEqual(len(projections),240)
        for node in projections:
            K,N=node['attrs']['K'],node['attrs']['N']
            for sms in (128,170):self.assertGreater(configuration(N,K,sms)['cache_bytes'],0)
    def test_native_geometry_depends_onN_andSMS(self):
        self.assertEqual(configuration(5376,21504,128)['threads'],256)
        self.assertEqual(configuration(5376,21504,170)['threads'],128)
        self.assertEqual(configuration(43008,5376,170)['threads'],256)
        self.assertEqual(configuration(5376,5376,128)['cache_bytes'],53248)
    def test_native_reverse_slices_exact_K_coverage_and_indices(self):
        p=plan(5376,21504,128)
        self.assertEqual(p['reductions'][0]['ordered_K_ranges'],[[14336,21504],[7168,14336],[0,7168]])
        for N,K in [(5376,21504),(5376,5376),(43008,5376),(16384,5376),(20480,5376)]:
            for sms in (128,170):
                q=plan(N,K,sms);self.assertEqual(sum(c['K_end']-c['K_begin'] for c in q['chunks']),N//q['config']['thread_N']*K)
    def test_unequal_FP32_reduction_is_not_a_precision_substitute(self):
        f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
        low,middle,high=2.**25,-2.**25,1.
        forward=f32(f32(low+middle)+high);native_order=f32(low+f32(middle+high))
        self.assertEqual(forward,1.);self.assertEqual(native_order,0.)
    def test_exact_current_Task126_rejects_full_shape(self):
        path=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source/python/mirage/mpk/persistent_kernel.py')
        tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PersistentKernel');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='gemma31b_original_qat_tile_layer')
        ns=dict(bfloat16='BF16',int32='I32');exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),ns)
        tensor=lambda shape,dtype:SimpleNamespace(shape=shape,dtype=dtype,stride=(shape[1],1))
        with self.assertRaisesRegex(ValueError,'M1N64K128'):
            ns[fn.name](SimpleNamespace(target_cc=120),tensor((1,21504),'BF16'),tensor((5376,2688),'I32'),tensor((5376,672),'BF16'),tensor((1,5376),'BF16'))
        with self.assertRaisesRegex(NotImplementedError,'Native256thread'):
            require_current_MPK_support(plan(5376,21504,128))
    def test_actual_native_source_reduction_contract(self):
        text=(NATIVE/'marlin_template.h').read_text()
        for anchor in ('thread_block_reduce();','barrier_acquire(&locks[locks_off], slice_idx);','global_reduce_fp32(slice_idx == 0, last);','frag_c_ptr[k * 4 + f] += sh_c_ptr[f];'):
            self.assertIn(anchor,text)
        self.assertIn('{128, 128, 256}',(NATIVE/'marlin.cu').read_text())
if __name__=='__main__':unittest.main()
