"""Full retained-input FP32 VJP gate with fused INT8 storage/decompression."""
import json
from pathlib import Path
import sys

try:
    from . import small_sft_int8_cache_probe as parent
    from . import small_sft_int8_cache as codec
except ImportError:
    import small_sft_int8_cache_probe as parent
    import small_sft_int8_cache as codec


def main():
    original_pack, original_unpack = parent.pack, parent.unpack
    checks = []

    def pack(torch, value):
        actual = codec.pack(torch, value)
        reference = original_pack(torch, value)
        restored = codec.unpack(torch, actual)
        expected = original_unpack(torch, actual)
        check = dict(shape=list(value.shape), coordinates=value.numel(),
                     codes_equal=bool(torch.equal(actual[0], reference[0])),
                     scales_byte_equal=bool(torch.equal(actual[1].view(torch.uint8), reference[1].view(torch.uint8))),
                     restored_byte_equal=bool(torch.equal(restored.view(torch.uint8), expected.view(torch.uint8))),
                     codes_range=[int(actual[0].min()), int(actual[0].max())],
                     scale_finite_positive=bool(torch.isfinite(actual[1]).all() & (actual[1] > 0).all()))
        checks.append(check)
        if not check['restored_byte_equal'] or not check['scale_finite_positive'] or check['codes_range'][0] < -127 or check['codes_range'][1] > 127:
            raise ValueError('Fused codec representation/decompression gate failed')
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        result = codec.pack(torch, value)
        end.record()
        end.synchronize()
        check['warm_pack_seconds'] = begin.elapsed_time(end) / 1000
        return result

    parent.pack, parent.unpack = pack, codec.unpack
    try:
        parent.main()
    finally:
        parent.pack, parent.unpack = original_pack, original_unpack
        if '--output' in sys.argv:
            output = Path(sys.argv[sys.argv.index('--output') + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / 'codec_checks.json').write_text(json.dumps(dict(checks=checks,
                scope='Full codec values checked outside VJP timing. FP32 dX numerical policy is unchanged. Producer/prepare includes these checks; warm_pack_seconds measures a separate already-compiled pack only.'), indent=2) + '\n')
    path = output / 'result.json'
    result = json.loads(path.read_text())
    result['scope'] = 'Fused Triton INT8 storage/decompression. Original full32K FP32 dX caps and native three BF16/F32 GEMMs/epilogue/sum. Useful forward and weights unchanged. VJP timing includes fused decompression/allocation. Producer+prepare includes codec verification, not clean forward timing. No DMA/SFT/quality/MFU claim.'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
