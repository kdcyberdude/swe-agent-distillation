"""CPU tree/order and untouched owner-store checks before GPU compilation."""
from pathlib import Path
import random
import struct
import unittest

HERE=Path(__file__).resolve().parent


def add(a,b):
    return struct.unpack('f',struct.pack('f',a+b))[0]


def original(values):
    values=list(values)
    for delta in (64,32,16,8,4,2,1):
        for lane in range(delta):values[lane]=add(values[lane],values[lane+delta])
    return values[0]


def shuffles(values):
    first=[add(values[lane],values[lane+64]) for lane in range(64)]
    warp=[add(first[lane],first[lane+32]) for lane in range(32)]
    for delta in (16,8,4,2,1):
        old=warp[:]
        warp=[add(old[lane],old[lane+delta] if lane+delta<32 else old[lane]) for lane in range(32)]
    return warp[0]


class Tests(unittest.TestCase):
    def test_same_finite_FP32_addition_tree(self):
        rng=random.Random(63)
        for _ in range(2000):
            values=[struct.unpack('f',struct.pack('f',rng.uniform(-1,1)*2**rng.randrange(-30,30)))[0] for _ in range(128)]
            self.assertEqual(struct.pack('f',original(values)),struct.pack('f',shuffles(values)))
        for values in ([0.]*128,[1.,-1.]*64,[2.**24,1.,-2.**24,1.]*32):
            self.assertEqual(struct.pack('f',original(values)),struct.pack('f',shuffles(values)))

    def test_owner_store_and_nonreduction_arithmetic_preserved(self):
        control=(HERE/'control.cuh').read_text()
        candidate=(HERE/'attention.cuh').read_text()
        marker='// Explicit separate owner write.'
        self.assertEqual(control[control.index(marker):],candidate[candidate.index(marker):])
        self.assertEqual(candidate.count('dot128_same_tree<D>'),2)
        self.assertIn('__shfl_down_sync(0xffffffff,total,n)',candidate)
        self.assertIn('float total=(parts[0]+parts[2])+(parts[1]+parts[3]);',candidate)

    def test_grouped_dots_and_position_order_match_original(self):
        import torch
        payload=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_full_step_v62/mpk/actual_attention_inputs.pt')
        cases=torch.load(payload,map_location='cpu',weights_only=True)
        for case in cases.values():
            query=case['query'][0].float().tolist()
            rows=case['keys'].float().tolist()
            original_dots=[];grouped_dots=[]
            for row in rows:
                partials=[]
                for tid in range(128):
                    total=0.
                    for d in range(tid,len(query),128):total=add(total,query[d]*row[d])
                    partials.append(total)
                original_dots.append(original(partials))
                warp=[]
                for lane in range(32):
                    parts=[]
                    for j in range(4):
                        total=0.
                        for d in range(lane+32*j,len(query),128):total=add(total,query[d]*row[d])
                        parts.append(total)
                    warp.append(add(add(parts[0],parts[2]),add(parts[1],parts[3])))
                for delta in (16,8,4,2,1):
                    old=warp[:]
                    warp=[add(old[lane],old[lane+delta] if lane+delta<32 else old[lane]) for lane in range(32)]
                grouped_dots.append(warp[0])
            self.assertEqual(original_dots,grouped_dots)
            self.assertEqual(max(original_dots),max(max(grouped_dots[i::4]) for i in range(4) if grouped_dots[i::4]))
            for count in (1,3,4,5,len(rows)):
                self.assertEqual(list(range(count)),[base+i for base in range(0,count,4) for i in range(4) if base+i<count])

    def test_actual_fixture_reader_rejects_nonfinite_or_wrong_position(self):
        import copy
        import torch
        from screen import validate_cases
        payload=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_full_step_v62/mpk/actual_attention_inputs.pt')
        cases=torch.load(payload,map_location='cpu',weights_only=True)
        validate_cases(cases)
        bad=copy.deepcopy(cases);bad['0']['query'][0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite represented'):
            validate_cases(bad)
        bad=copy.deepcopy(cases);bad['4']['valid_stop']-=1
        with self.assertRaisesRegex(ValueError,'validity'):
            validate_cases(bad)

    def test_actual_current_output_passes_FP64_and_large_outlier_fails(self):
        import torch
        from screen import validate_cases,reference,compare
        payload=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_full_step_v62/mpk/actual_attention_inputs.pt')
        cases=validate_cases(torch.load(payload,map_location='cpu',weights_only=True))
        for case in cases.values():
            expected=reference(case)
            self.assertTrue(compare(case['control_output'],expected)['passed'])
            bad=case['control_output'].clone();bad[0,0]+=100
            self.assertFalse(compare(bad,expected)['passed'])


if __name__=='__main__':unittest.main()
