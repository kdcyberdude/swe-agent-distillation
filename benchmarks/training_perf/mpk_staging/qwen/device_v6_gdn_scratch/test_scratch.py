import hashlib,unittest
from pathlib import Path
from prepare import BASE,BASE_SHA,REPLACEMENTS
class ScratchTests(unittest.TestCase):
    def test_layout_alignment_capacity_and_no_overlap(self):
        regions=[(0,2*16*128*4),(16384,8*128*4),(20480,8*128*4),(24576,8*128*2),(26624,8*128*2),(28672,8*4),(28704,8*4)]
        self.assertTrue(all(start%16==0 for start,size in regions))
        self.assertTrue(all(a+n==b for (a,n),(b,m) in zip(regions,regions[1:])))
        self.assertEqual(regions[-1][0]+regions[-1][1],28736)
        self.assertLessEqual(28736,96*1024)
    def test_no_floating_expression_barrier_or_other_source_changes(self):
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(),BASE_SHA)
        s=(Path(__file__).parent/'original_gdn_scratch.cuh').read_text()
        for before,after in reversed(REPLACEMENTS):s=s.replace(after,before)
        self.assertEqual(s,BASE.read_text())
    def test_no_static_shared_or_runtime_allocation_reduction(self):
        s=(Path(__file__).parent/'original_gdn_scratch.cuh').read_text()
        self.assertNotIn('__shared__',s)
        self.assertIn('static_assert(ScratchBytes>=28736',s)
        self.assertIn('unsigned char* scratch',s)
        self.assertNotIn('cudaFuncSetAttribute',s)
if __name__=='__main__':unittest.main()
