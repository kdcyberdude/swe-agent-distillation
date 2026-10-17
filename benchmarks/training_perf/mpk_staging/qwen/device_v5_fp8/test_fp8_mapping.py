import math
from pathlib import Path
import struct
import unittest


def decode_e4m3(bits):
    sign=-1. if bits&128 else 1.;exponent=(bits>>3)&15;mantissa=bits&7
    if exponent==15 and mantissa==7:return float('nan')
    return sign*(mantissa*2.**-9 if exponent==0 else (1.+mantissa/8)*2.**(exponent-7))


class OriginalFP8Tests(unittest.TestCase):
    def test_original_E4M3FN_bits_are_not_a_new_quantizer(self):
        self.assertEqual(decode_e4m3(0x7e),448.)
        self.assertEqual(decode_e4m3(0xfe),-448.)
        self.assertEqual(decode_e4m3(1),2.**-9)
        self.assertLess(math.copysign(1.,decode_e4m3(0x80)),0)
        self.assertTrue(math.isnan(decode_e4m3(0x7f)))
        self.assertEqual(sum(math.isfinite(decode_e4m3(i)) for i in range(256)),254)
    def test_FP8_m16n8k32_fragment_coordinates_cover_full_operands(self):
        A=set();B=set()
        for lane in range(32):
            group,pair=lane//4,lane%4
            for row in (group,group+8):
                for start in (pair*4,pair*4+16):
                    for byte in range(4):A.add((row,start+byte))
            for start in (pair*4,pair*4+16):
                for byte in range(4):B.add((start+byte,group))
        self.assertEqual(A,{(m,k) for m in range(16) for k in range(32)})
        self.assertEqual(B,{(k,n) for k in range(32) for n in range(8)})
    def test_M5_output_and_original128scale_blocks(self):
        outputs=[]
        for warp in range(4):
            for tile in range(2):
                for lane in range(32):
                    group,pair=lane//4,lane%4
                    for row in (group,group+8):
                        if row<5:
                            for half in range(2):outputs.append((row,warp*16+tile*8+pair*2+half))
        self.assertEqual(len(outputs),5*64);self.assertEqual(len(set(outputs)),5*64)
        self.assertEqual(17408//128,136)
        for first in (0,64,128,192):self.assertEqual(first//128,(first+63)//128)
    def test_fused_scale_accumulation_must_not_be_replaced_by_two_roundings(self):
        f32=lambda v:struct.unpack('<f',struct.pack('<f',v))[0]
        x,y=1.+2.**-23,1.-2.**-23
        self.assertEqual(f32(f32(x*y)-1.),0.)
        self.assertEqual(f32(x*y-1.),-2.**-46)
        source=(Path(__file__).parent/'qwen_original_fp8.cuh').read_text()
        self.assertIn('__fmaf_rn(__fmul_rn(dot[0],sa0),sw,accumulated[0])',source)
        self.assertIn('m16n8k32.row.col.f32.e4m3.e4m3.f32',source)
        self.assertNotIn('__shared__',source)


if __name__=='__main__':unittest.main()
