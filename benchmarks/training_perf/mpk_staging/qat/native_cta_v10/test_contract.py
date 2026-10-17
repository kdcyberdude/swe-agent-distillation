from pathlib import Path
import hashlib,unittest
from contract import binding,fragment_index,native_B1_epilogue_map,event_DAG,validate_controls
from extract import extract,NATIVE,SHA
class NativeExtractionTests(unittest.TestCase):
    def test_actual_selected256_rejected(self):
        with self.assertRaisesRegex(NotImplementedError,'selected256'):binding(5376,21504,128)
        with self.assertRaises(NotImplementedError):binding(43008,5376,170)
    def test_fullK_original128_dispatch_and_unique_rows(self):
        p=binding(5376,21504,170);self.assertEqual(p['config']['thread_K'],128);self.assertEqual(p['config']['thread_N'],64)
        rows=[r for t in p['tasks'] for r in t['output_rows']]
        self.assertEqual(sorted(rows),list(range(p['partials']['shape'][0])))
        self.assertEqual(p['shared_bytes'],34816)
        self.assertEqual([c['K_begin'] for t in p['tasks'] for c in t['chunks'] if c['output_tile']==0],[0,10752])
    def test_actual_CTA_event_DAG_and_immutable_offsets(self):
        p=binding(5376,21504,170);nodes=event_DAG(p);names={n["name"] for n in nodes}
        self.assertTrue(all(set(n["depends"])<=names for n in nodes))
        self.assertEqual(len({r for t in p["tasks"] for r in t["output_rows"]}),p["partials"]["shape"][0])
        validate_controls(p,p["tile_row_offsets"],p["partials"]["shape"])
        with self.assertRaises(ValueError):validate_controls(p,[-1]+p["tile_row_offsets"][1:],p["partials"]["shape"])
    def test_native_fragment_export_addresses(self):
        for n in (64,128):
            indices={fragment_index(n,l,g,f) for l in range(n//2) for g in (0,2,4,6) for f in range(4)}
            self.assertEqual(len(indices),8*n);self.assertLess(max(indices),16*n)
            self.assertTrue(all(((i//4)//(n//2))%2==0 for i in indices))
    def test_native_compute_pipeline_and_local_reduction_unchanged(self):
        original,changed,removed=extract();self.assertEqual(hashlib.sha256(NATIVE.read_bytes()).hexdigest(),SHA)
        self.assertEqual(changed,(Path(__file__).parent/'original_CTA_partials.cuh').read_text())
        # Whole contiguous arithmetic block, including all MMA/cp.async and local
        # warp reduction, remains byte-identical (virtual-grid setup is earlier).
        a=original.index('  // Start global fetch and register load pipelines.')
        b=original.index('      if (slice_count > 1 && !use_atomic_add) {',a)
        self.assertIn(original[a:b],changed)
        self.assertIn('global_reduce_fp32(slice_idx == 0, last);',removed)
        self.assertNotIn('global_reduce_fp32(slice_idx == 0, last);',changed)
        self.assertIn('Licensed under the Apache License, Version 2.0',changed)
        self.assertNotIn('gridDim.x',changed);self.assertNotIn('blockIdx.x',changed)
    def test_exact_native_B1_epilogue_shuffle_map(self):
        for n in (64,128):
            indices=native_B1_epilogue_map(n)
            self.assertEqual(len(indices),n);self.assertEqual(len(set(indices)),n)
            self.assertTrue(all(((i//4)//(n//2))%2==0 for i in indices))
    def test_native_epilogue_retained_unmodified_but_not_executed(self):
        a,b,_=extract();start=a.index('  auto write_result =');end=a.index('  // Start global fetch',start)
        self.assertIn(a[start:end],b)
        self.assertNotIn('        write_result(last);',b)
if __name__=='__main__':unittest.main()
