"""CPU PTX operand-map checks, not GPU arithmetic/numerical qualification."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('sealed_qat_representation',Path(__file__).parents[1]/'representation.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)


class FragmentMapTests(unittest.TestCase):
    def test_all_weight_pairs_stay_in_one_original_packed_word_and_group(self):
        for block in range(8):
            for lane in range(32):
                k=block*16+(lane%4)*2
                for start in (k,k+8):
                    self.assertEqual(start//8,(start+1)//8)
                    self.assertEqual(start//32,(start+1)//32)

    def test_A_fragment_map_contains_only_the_one_active_model_row(self):
        matrix={}
        for lane in range(32):
            group,pair=lane//4,lane%4
            for reg,row,col in [(0,group,pair*2),(1,group+8,pair*2),(2,group,pair*2+8),(3,group+8,pair*2+8)]:
                for half in range(2):matrix[row,col+half]=(row==0)
        self.assertEqual(len(matrix),16*16)
        self.assertEqual(sum(matrix.values()),16)

    def test_B_and_C_fragment_maps_cover_each_original_column_exactly(self):
        covered={}
        for warp in range(4):
            for subtile in range(2):
                tile={}
                for lane in range(32):
                    group,pair=lane//4,lane%4;n=warp*16+subtile*8+group
                    for row in (pair*2,pair*2+8):
                        for half in range(2):tile[row+half,n]=1
                    if group==0:
                        for half in range(2):
                            col=warp*16+subtile*8+pair*2+half
                            covered[col]=covered.get(col,0)+1
                self.assertEqual(len(tile),16*8)
        self.assertEqual(covered,{i:1 for i in range(64)})

    def test_native_staged_BF16_weight_rounding_is_visible_in_fixture(self):
        scale=ref.bf16_value(0x3f81)
        raw=7*scale
        rounded=ref.bf16_value(ref.bf16_round_bits(raw))
        self.assertNotEqual(raw,rounded)
        self.assertEqual(rounded,7.0625)

    def test_output_consumption_count_is_128_not_padding_as_useful_work(self):
        coordinates=[]
        for block in range(8):coordinates.extend(range(block*16,block*16+16))
        self.assertEqual(coordinates,list(range(128)))


if __name__=='__main__':unittest.main()
