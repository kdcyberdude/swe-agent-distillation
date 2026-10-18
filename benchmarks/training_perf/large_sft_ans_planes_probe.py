"""Lossless ANS byte-plane screen with transforms included in packet timing.

The retained CPU fields suggest independent sign/mantissa and exponent models
need about10.1bits/value before headers, versus the current12.3bit records.
This is a separate integer layout proposal; neither entropy nor a byte proof
establishes whole-model fit or speed.
"""
from types import FunctionType

try:
    from . import large_sft_ans_probe as parent
    from . import large_sft_ans_latency_probe as latency
    from . import large_sft_ans_byte_planes as planes
except ImportError:
    import large_sft_ans_probe as parent
    import large_sft_ans_latency_probe as latency
    import large_sft_ans_byte_planes as planes


def validate(plan):
    latency.validate(plan)
    assert plan['ANS_chunk_bytes'] == 262144
    assert plan['ANS_data_type'] == '|u1' and plan['ANS_transform'] == 'sign_mantissa_exponent_planes'
    return plan


def source():
    original = latency.source()
    changes = [
        ("nvcomp.Codec(algorithm='ANS', data_type='<f2',", "nvcomp.Codec(algorithm='ANS', data_type='|u1',", 2),
        ("codec.decode(encoded, data_type='<i2',", "codec.decode(encoded, data_type='|u1',", 1),
        ("codec.decode(packed, data_type='<i2',", "codec.decode(packed, data_type='|u1',", 1),
        ("source = nvcomp.as_array(words, cuda_stream=stream)",
         "word_wire = _planes.pack(torch, words.view(torch.bfloat16))\n"
         "        source = nvcomp.as_array(word_wire, cuda_stream=stream)", 1),
        ("actual = logical_bytes(torch, decoded)[0].view(torch.int16)",
         "actual = _planes.unpack(torch, logical_bytes(torch, decoded)[0]).view(torch.int16)", 1),
        ("        report['all_word_controls'].append(dict(physical_gpu=card, exact_words=65536,",
         "        for mask_length in (1, 397, 1027):\n"
         "            masked = _planes.pack(torch, words[:mask_length].view(torch.bfloat16))\n"
         "            restored_mask = _planes.unpack(torch, masked).view(torch.int16)\n"
         "            assert torch.equal(restored_mask, words[:mask_length])\n"
         "        del masked, restored_mask\n"
         "        report['all_word_controls'].append(dict(physical_gpu=card, exact_words=65536, integer_plane_mask_lengths=[1,397,1027],", 1),
        ("del words, source, config, encoded, decoded, actual, codec",
         "del words, word_wire, source, config, encoded, decoded, actual, codec", 1),
        ("                input_arrays = [nvcomp.as_array(part.view(torch.int16), cuda_stream=stream) for part in parts]\n"
         "                source = input_arrays[0] if layout == 'whole' else nvcomp.as_arrays(input_arrays, cuda_stream=stream)\n",
         "                # Plane inputs are produced inside each timed encode call.\n", 1),
        ("                def encode():\n                    encoded = codec.encode(source, compression_config=cc)",
         "                def encode():\n"
         "                    plane_parts = [_planes.pack(torch, part) for part in parts]\n"
         "                    arrays = [nvcomp.as_array(part, cuda_stream=stream) for part in plane_parts]\n"
         "                    source = arrays[0] if layout == 'whole' else nvcomp.as_arrays(arrays, cuda_stream=stream)\n"
         "                    encoded = codec.encode(source, compression_config=cc)", 1),
        ("temporaries=(encoded, buffers, views)", "temporaries=(encoded, buffers, views, plane_parts, arrays, source)", 1),
        ("tensors=[logical_bytes(torch, buffer)[0].view(torch.int16) for buffer in buffers]",
         "tensors=[_planes.unpack(torch, logical_bytes(torch, buffer)[0]).view(torch.int16) for buffer in buffers]", 1),
        ("codec, cc, dc, source, input_arrays, parts", "codec, cc, dc, parts", 1),
        ("ANS_execution_policy=plan['ANS_execution_policy'],",
         "ANS_execution_policy=plan['ANS_execution_policy'], ANS_data_type=plan['ANS_data_type'], ANS_transform=plan['ANS_transform'],", 1),
    ]
    changed = original
    for before, after, count in changes:
        assert changed.count(before) == count, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, _ in reversed(changes):
        inverse = inverse.replace(after, before)
    assert inverse == original
    return changed


scope = {**parent.run.__globals__, '__file__':__file__, '__doc__':__doc__, '_planes':planes}
exec(compile(source(), __file__+':same_screen_with_timed_integer_planes', 'exec'), scope)
run = scope['run']
original = parent.main
main = FunctionType(original.__code__, {**original.__globals__, 'validate':validate, 'run':run,
    '__file__':__file__, '__doc__':__doc__}, original.__name__, original.__defaults__, original.__closure__)


if __name__ == '__main__':
    main()
