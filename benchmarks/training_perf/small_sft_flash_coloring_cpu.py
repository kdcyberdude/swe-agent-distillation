"""Prove disjoint local FlashAttention dQ writers before implementing a launcher."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


TOKENS = (32140, 32101, 32212, 32142, 32078, 32157)
M, N, LEFT, COLORS = 64, 32, 511, 18
SOURCE_SHA = 'e5667e3eafc52d602bd1fec464eeaecd463080ceb56f0ae69402ca21eec78c25'


def writers(length):
    # These are whole query tiles touched by native 1colblock, including masked
    # coordinates. Proving disjoint tiles also excludes races on padded zeros.
    result = [[] for _ in range((length + M - 1)//M)]
    for block in range((length + N - 1)//N):
        first = block*N//M
        stop = min(len(result), ((block + 1)*N + LEFT + M - 1)//M)
        for query in range(first, stop):
            result[query].append(block)
    return result


def prove(length):
    tiles = writers(length)
    blocks = (length + N - 1)//N
    phases = [list(range(color, blocks, COLORS)) for color in range(COLORS)]
    assert Counter(block for phase in phases for block in phase) == Counter(range(blocks))
    assert all(len({block % COLORS for block in group}) == len(group) for group in tiles)
    assert max(map(len, tiles)) == COLORS
    # Seventeen phases are insufficient even though a single row has fewer
    # writers: the native atomics update an entire 64-row query tile.
    collision = next((query, group) for query, group in enumerate(tiles)
                     if len({block % (COLORS-1) for block in group}) < len(group))
    rounded = ((length + 127)//128)*128
    accumulator = rounded*8*256*4
    return dict(tokens=length, key_blocks=blocks, query_tiles=len(tiles),
                covered_key_blocks_once=True, phases=COLORS,
                same_phase_query_tile_writers_disjoint=True,
                seventeen_phase_collision=dict(query_tile=collision[0], key_blocks=collision[1]),
                blocks_per_phase=[len(phase) for phase in phases],
                native_accumulator_bytes=accumulator,
                proposed_accumulator_bytes=accumulator,
                source_strict_deterministic_accumulator_bytes=16*accumulator,
                receiver_strict_deterministic_accumulator_bytes=22*accumulator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = (args.sources/'flash_bwd_kernel.h').read_bytes()
    assert hashlib.sha256(source).hexdigest() == SOURCE_SHA
    text = source.decode()
    required = [
        'm_block_max = std::min(m_block_max, cute::ceil_div((n_block + 1) * kBlockN + binfo.actual_seqlen_q - binfo.actual_seqlen_k + params.window_size_left, kBlockM));',
        ': std::max(0, (n_block * kBlockN + binfo.actual_seqlen_q - binfo.actual_seqlen_k - params.window_size_right) / kBlockM);',
        'for (; m_block >= m_block_min; --m_block)',
        '/*Seq_parallel=*/true>(params, bidb, bidh, n_block);',
    ]
    assert all(text.count(value) == 1 for value in required)
    profile = json.loads(args.profile.read_text())
    kernels = []
    for rank in (0, 2):
        rows = [row for row in profile['rows'][rank]['operator_kernels']
                if 'flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel' in row['kernel']]
        assert len(rows) == 1
        assert 'Flash_bwd_kernel_traits<(int)256, (int)64, (int)32, (int)8,' in rows[0]['kernel']
        kernels.append(dict(rank=rank, name=rows[0]['kernel'], calls=rows[0]['count']))
    report = dict(passed=True, rows=[prove(length) for length in TOKENS],
                  native_kernels=kernels, source_sha256=SOURCE_SHA,
                  proposed_schedule='Native preprocess/zero once; 18 ordered same-stream phases, '
                                    'n_block=18*blockIdx.x+color; native convert_dQ once.',
                  preserved='Every original 1colblock exactly once, all QK/dP/dQ/dK/dV products, '
                            'native per-block instructions, one FP32 dQ workspace and final BF16 casts.',
                  restrictions='Equal full Q/K lengths, batch1, 8 represented heads, D256 BF16, '
                               'M64/N32, left511/right0, dropout0, original native local mask.',
                  scope='CPU conflict/coverage and source/profile correspondence proof only. '
                        'No new launcher is implemented. No CUDA, floating-point accuracy, '
                        'actual repeatability, performance, whole-model or MFU qualification. '
                        'Future operation gate must compare repeated outputs and original FP64 '
                        'Y/dQ/dK/dV limits, retaining native dK/dV byte checks and all products.')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
