import numpy as np
import pytest

from inference_adk_qat_sampling_replay import noise, philox4x32, randint, uniform


# DEShawResearch/random123/tests/kat_vectors: official Philox4x32-10 answers.
@pytest.mark.parametrize('words', [
    '00000000 00000000 00000000 00000000 00000000 00000000 6627e8d5 e169c58d bc57ac4c 9b00dbd8',
    'ffffffff ffffffff ffffffff ffffffff ffffffff ffffffff 408f276d 41c83b0e a20bc7c6 6d5451fd',
    '243f6a88 85a308d3 13198a2e 03707344 a4093822 299f31d0 d16cfe09 94fdcceb 5001e420 24126ea1'])
def test_official_integer_known_answers(words):
    values = [int(w, 16) for w in words.split()]
    assert tuple(map(int, philox4x32(values[:4], values[4:6]))) == tuple(values[6:])


def test_signed_seed_and_high_counter_bits_are_not_dropped():
    offsets = np.array([0, 31496, 2**32 + 31496], dtype=np.uint64)
    expected = [int(philox4x32((int(p)&(2**32-1),int(p)>>32,0,0), (2**32-1,2**32-1))[0])
                for p in offsets]
    assert randint(-1, offsets).tolist() == expected
    assert expected[1] != expected[2]


def test_uniform_fold_and_fp32_range_match_installed_source():
    offsets = np.arange(1000, dtype=np.uint64)
    signed = randint(42, offsets).view(np.int32).astype(np.int64)
    expected = np.where(signed < 0, -signed-1, signed).astype(np.float32)*np.float32(4.6566127342e-10)
    values = uniform(42, offsets)
    assert np.array_equal(values, expected) and values.dtype == np.float32
    assert np.all((0 <= values) & (values < 1))


def test_repeated_draws_are_position_keyed_and_logs_stay_finite():
    first = noise(42, 31496, 1000)
    assert np.array_equal(first, noise(42, 31496, 1000))
    assert not np.array_equal(first, noise(42, 31497, 1000))
    assert np.isfinite(first).all() and np.isfinite(noise(42,31496,1000,use_fp64=True)).all()
