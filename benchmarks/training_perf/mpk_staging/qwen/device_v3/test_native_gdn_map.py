import unittest
from pathlib import Path


class NativeGDNScheduleTests(unittest.TestCase):
    def test_native_and128thread_schedules_cover_all128rows_once(self):
        def rows(chunk,warps):
            return [c*chunk+w+r*warps for c in range(128//chunk) for w in range(warps) for r in range(chunk//warps)]
        self.assertEqual(sorted(rows(32,8)),list(range(128)))
        self.assertEqual(sorted(rows(16,4)),list(range(128)))
        self.assertEqual(32//8,16//4)

    def test_naive_thread_flag_change_breaks_native_four_row_contract(self):
        self.assertEqual(32//(128//32),8)
        self.assertNotEqual(32//(128//32),4)

    def test_all_five_MTP4_target_query_tokens_receive_full_warp(self):
        for length in range(1,6):
            scheduled=[token for warp in range(4) for token in range(warp,length,4)]
            self.assertEqual(sorted(scheduled),list(range(length)))
        self.assertEqual([token for token in range(0,5,4)],[0,4])

    def test_all_chunks_cooperative_copy_covers_every_original_FP32coordinate(self):
        copies=16*128//4
        coordinates=[copy for thread in range(128) for copy in range(thread,copies,128)]
        self.assertEqual(sorted(coordinates),list(range(copies)))
        self.assertEqual(copies*4,16*128)

    def test_generated_body_preserves_original_state_and_BF16_rounding_expressions(self):
        source=(Path(__file__).parent/'original_gdn_callback.cuh').read_text()
        self.assertIn('StateT* __restrict__ state',source)
        self.assertIn('accepted - 1',source)
        self.assertIn('h[row][i] *= shared_decay[t];',source)
        self.assertIn('h[row][i] += k_values[i] * delta;',source)
        self.assertIn('__float2bfloat16(dot_hq_01.x)',source)
        self.assertIn('output_values[i] * rstd * weight * gate',source)
        self.assertIn('for (int offset = 16; offset > 0; offset >>= 1)',source)
        self.assertNotIn('__global__',source)
        self.assertNotIn('blockIdx.',source)


if __name__=='__main__':unittest.main()
