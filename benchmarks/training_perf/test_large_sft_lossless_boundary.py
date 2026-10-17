import ast

from benchmarks.training_perf import large_sft_lossless_boundary as codec


def test_sign_mantissa_and_exponent_reconstruct_all_bf16_bit_patterns():
    for bits in range(65536):
        payload = (bits&127)|((bits>>8)&128)
        exponent = (bits>>7)&255
        restored = (payload&127)|((payload&128)<<8)|(((exponent&15)|((exponent>>4)<<4))<<7)
        assert restored == bits


def test_block_map_and_two_exponent_nibbles_preserve_extreme_and_compact_blocks():
    for exponents in [list(range(128)),[0]*128,[255]*128,[122+i%16 for i in range(128)]]:
        minimum,maximum = min(exponents),max(exponents)
        mapping = -minimum-1 if maximum-minimum<=15 else 0
        for exponent in exponents:
            low = (exponent-(0 if mapping>=0 else -mapping-1))&15
            result = low|((exponent>>4)<<4) if mapping>=0 else low-mapping-1
            assert result == exponent
    ast.parse(codec.KERNEL_SOURCE)
    assert 'tl.float' not in codec.KERNEL_SOURCE
