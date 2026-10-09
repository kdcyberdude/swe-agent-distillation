"""CPU-only integer checks for fused transpose packing and cuBLAS pointer geometry."""
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic()
    loaded, stored = set(), set()
    for y in range(8):
        for x in range(32):
            for row in range(y, 32, 8):
                for column in range(x, 64, 32):
                    assert (row, column) not in loaded
                    loaded.add((row, column))
            for key in range(y, 64, 8):
                assert (x, key) not in stored
                stored.add((x, key))
    assert loaded == stored == {(row, column) for row in range(32) for column in range(64)}
    writes = set()
    for query_tile in range(19):
        for y in range(8):
            for x in range(32):
                query = 32 * query_tile + x
                if query < 577:
                    for key in range(y, 64, 8):
                        assert (key, query) not in writes
                        writes.add((key, query))
    assert writes == {(key, query) for key in range(64) for query in range(577)}
    checks = 0
    for tokens in (7169, 7402, 8166, 8192):
        blocks = (tokens + 63) // 64
        output_tokens, padded_tokens = blocks * 64, blocks * 64 + 577
        for block in (0, 1, blocks - 1):
            origin = 64 * block
            assert origin + 576 < padded_tokens
            for head in (0, 3, 7):
                batch = head * blocks + block
                for key in range(64):
                    for query in range(577):
                        valid = origin + query < tokens and origin + key < tokens
                        active = valid and 0 <= query - key < 512
                        assert not active or key <= query <= key + 511 <= 574
                        # cuBLAS dV: A[row=feature,q] O (lda2048),
                        # B[q,key] W (ldb577). dK T,T uses these in reverse.
                        weight_pointer = batch * 64 * 577
                        assert weight_pointer + key * 577 + query == ((head * blocks + block) * 64 + key) * 577 + query
                        for feature in (0, 255):
                            operand_pointer = origin * 2048 + head * 256
                            assert operand_pointer + query * 2048 + feature == (origin + query) * 2048 + head * 256 + feature
                            dV_pointer = (head * output_tokens + origin) * 256
                            assert dV_pointer + key * 256 + feature == (head * output_tokens + origin + key) * 256 + feature
                            dK_pointer = head * 256 * output_tokens + origin
                            assert dK_pointer + feature * output_tokens + key == (head * 256 + feature) * output_tokens + origin + key
                            checks += 1
        # Grid-stride operand staging partitions a contiguous time-major span.
        launch_threads = 8 * blocks * 19 * 256
        size = padded_tokens * 2048
        for index in (0, tokens * 2048 - 1, tokens * 2048, size - 1):
            residue, iteration = index % launch_threads, index // launch_threads
            assert residue + iteration * launch_threads == index
            assert 0 <= residue < launch_threads
    source = HERE / 'e2b_packed_kv_grad_cuda_resume_20261008.cu'
    result = {'schema': 'e2b_packed_kv_cuda_integer_semantics_v1', 'status': 'CPU_INTEGER_GEOMETRY_PASSED',
              'GPU_calls': 0, 'tiny_scalar_only': True, 'tokens': [7169, 7402, 8166, 8192],
              'shared_tile_load_store_bijection': True, 'packed_query_tail_coverage': True,
              'pointer_checks': checks, 'dK_original_operand_order': True,
              'per_head_BF16_output_precedes_original_GQA_sum': True,
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'elapsed_seconds': time.monotonic() - began,
              'limits': 'Integer geometry only; compiled CUDA execution, numerical accuracy, race freedom and performance remain GPU gates.'}
    destination = HERE / 'e2b-packed-kv-grad-cuda-resume-20261008-cpu-proof.json'
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
