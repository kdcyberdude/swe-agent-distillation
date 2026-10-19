"""Run original restoration tests plus native-warmup policy checks and full CLI."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_compressed_pool_model_cpu.py').read_text()
    for before,after in [
        ("str(folder/'test_small_sft_compressed_pool_model.py')",
         "str(folder/'test_small_sft_native_add_model.py'), str(folder/'test_small_sft_native_add_model_warm.py')"),
        ('small_sft_compressed_pool_model_run.py','small_sft_native_add_model_warm_run.py'),
        ("    parser.add_argument('--library', type=Path, required=True)",
         "    parser.add_argument('--library', type=Path, required=True)\n"
         "    parser.add_argument('--selector-library', type=Path, required=True)"),
        ("'--compressed-pool-library', str(args.library), '--help'",
         "'--compressed-pool-library', str(args.library), '--native-add-pool-library', str(args.selector_library), '--help'"),
    ]:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':CPU','exec'))
