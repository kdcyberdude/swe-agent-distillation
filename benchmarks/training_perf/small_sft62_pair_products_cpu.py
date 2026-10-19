"""Bounded exact paired-product/layout/VJP proof before component timing."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:raise ValueError('Original CPU runner seam changed')
source = source.replace(before,"str(folder/'test_small_sft62_pair_products.py'),",1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Actual paired product output geometry/storage separation and both branches weighted input VJP in FP64, ragged rows; no GPU calls/performance claim')
exec(compile(source,__file__+':CPU','exec'),globals())

if __name__ == '__main__':
    import hashlib,json,torch
    import small_sft62_pair_products_probe as probe
    result_path = a.output/'result.json'
    proof = json.loads(result_path.read_text())
    proof['matrix_sha256'] = {str(layer):[hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        for value in probe.weights(layer)] for layer in (0,34)}
    proof['fixture_sha256'] = hashlib.sha256(probe.FIXTURE.read_bytes()).hexdigest()
    if torch.cuda.is_initialized(): raise ValueError('CPU preparation must not initialize CUDA')
    result_path.write_text(json.dumps(proof,indent=2)+'\n')
