"""One native64-row/shared-Q resource hypothesis; no tile sweep or CUDA."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_native_pv_cpu.py').read_text()
    edits = [
        ('import small_sft_gluon_shared_native_pv as candidate',
         'import small_sft_gluon_shared_native_rows as candidate'),
        ('    edits = [\n',
         "    edits = [\n        ('len(mma)==128', 'len(mma)==256'),\n"
         "        ('len(mma)/32', 'len(mma)/64'),\n"),
        ('shared_M32_native_PV', 'shared_M64_native_PV'),
        ('One shared M32N64W8 native QK2x4/PV1x8 candidate',
         'One shared M64N64W8 native QK2x4/PV1x8 candidate'),
        ('test_small_sft_gluon_shared_native_pv.py', 'test_small_sft_gluon_shared_native_rows.py'),
    ]
    for before, after in edits:
        assert source.count(before)==1
        source = source.replace(before, after, 1)
    exec(compile(source, __file__+':CPU', 'exec'))
