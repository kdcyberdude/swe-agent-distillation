import ast
from pathlib import Path
import unittest

from representation import pack8,unpack8,bf16_value,bf16_round_bits,checkpoint_element,oracle_dot,marlin_group32_scale_permutation


class RepresentationTests(unittest.TestCase):
    def test_known_storage_words_prove_unsigned_offset8_not_twos_complement(self):
        self.assertEqual(pack8((-8,)*8),0)
        self.assertEqual(pack8((0,)*8),-2004318072)  # I32 0x88888888
        self.assertEqual(pack8((7,)*8),-1)
        self.assertEqual(unpack8(0),(-8,)*8)
        self.assertEqual(unpack8(-1),(7,)*8)
        self.assertEqual(pack8(tuple(range(-8,0))),0x76543210)

    def test_all_nibble_values_and_positions_roundtrip(self):
        for position in range(8):
            for value in range(-8,8):
                values=[0]*8;values[position]=value
                self.assertEqual(unpack8(pack8(values)),tuple(values))

    def test_group_boundary_and_scale_bits_preserved(self):
        words=[pack8((1,)*8)]*8;scales=[0x3f80,0x4000]  #1,2
        self.assertEqual(checkpoint_element(words,scales,31),(1,1.))
        self.assertEqual(checkpoint_element(words,scales,32),(1,2.))
        self.assertEqual(oracle_dot([0x3f80]*64,words,scales),96.)
        self.assertEqual(scales,[0x3f80,0x4000])

    def test_rounded_weight_oracle_is_explicitly_distinct(self):
        words=[pack8((7,)*8)]*4;scale=[0x3f81]
        exact=oracle_dot([0x3f80]*32,words,scale)
        rounded=oracle_dot([0x3f80]*32,words,scale,rounded_dequant=True)
        self.assertNotEqual(exact,rounded)
        self.assertEqual(bf16_value(bf16_round_bits(1.00390625)),1.)  #halfwayeven
        self.assertEqual(bf16_value(bf16_round_bits(1.01171875)),1.015625)

    def test_native_scale_permutation_matches_actual_source_without_torch_import(self):
        root=Path(__file__).resolve().parents[4]
        path=root/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils.py'
        tree=ast.parse(path.read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_scale_perms')
        namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
        native,_=namespace['get_scale_perms']()
        scales=[[0x3f00+n*2+g for g in range(2)] for n in range(64)]
        actual,shape=marlin_group32_scale_permutation(scales)
        transposed=[scales[n][g] for g in range(2) for n in range(64)]
        expected=tuple(transposed[start+i] for start in range(0,128,64) for i in native)
        self.assertEqual(actual,expected);self.assertEqual(shape,(2,64))

    def test_invalid_nibble_layout_group_and_nonfinite_scale_rejected(self):
        for values in [(8,)*8,(-9,)*8,(0,)*7]:
            with self.assertRaises(ValueError):pack8(values)
        with self.assertRaises(ValueError):checkpoint_element([0]*4,[0x3f80],0,layout='marlin')
        with self.assertRaises(ValueError):checkpoint_element([0]*4,[],0)
        with self.assertRaises(ValueError):bf16_value(0x7f80)
        with self.assertRaises(ValueError):marlin_group32_scale_permutation([[0x3f80] for _ in range(64)])


if __name__=='__main__':unittest.main()
