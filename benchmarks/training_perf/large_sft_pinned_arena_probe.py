"""Eight distinct retained-input roots: live pinned bytes and exact roundtrip."""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_run as base
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_pinned_arena as arena
except ImportError:
    import large_sft_run as base
    import large_sft_lossless_boundary as codec
    import large_sft_pinned_arena as arena


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    assert base.sha(plan['capture']['path']) == plan['capture']['sha256']
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    gpu = plan['physical_gpu']
    assert gpu in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[gpu]
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('150second pinned screen')))
    signal.alarm(150)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    values = load_file(plan['capture']['path'])
    value = values['inputs'].cuda()
    del values
    old_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    report = dict(schema='large_sft_pinned_arena_screen_v1',physical_gpu=gpu,
        source_sha256=plan['source_sha256'],capture=plan['capture'],actual_checkpoint_roots=False,
        MFU_qualified=False,training_quality_qualified=False,trials=[])
    try:
        for mode in ['original_per_root','compressed_shared_slabs']:
            for repetition in range(3):
                torch.cuda.synchronize()
                temporary = torch.empty(1,pin_memory=True,dtype=torch.uint8)
                del temporary
                before = torch.cuda.memory.host_memory_stats()
                pool = arena.PinnedArena(torch) if mode == 'compressed_shared_slabs' else None
                saved = []
                start = time.perf_counter()
                for index in range(8):
                    bits = value.view(torch.int16)^(index+13*repetition)
                    if pool is None:
                        host = torch.empty_like(bits,device='cpu',pin_memory=True)
                        host.copy_(bits,non_blocking=False)
                        saved.append(host)
                    else:
                        encoded,metadata = codec.encode(torch,bits.view(torch.bfloat16))
                        saved.append((pool.store(encoded),metadata))
                        del encoded
                    del bits
                after_store = torch.cuda.memory.host_memory_stats()
                if pool is not None:pool.release()
                equal = True
                for index in reversed(range(8)):
                    if pool is None:restored = saved[index].to('cuda',non_blocking=True)
                    else:
                        pieces,metadata = saved[index]
                        restored = codec.decode(torch,arena.load(torch,pieces,'cuda'),metadata).view(torch.int16)
                    equal &= bool(torch.equal(restored^(index+13*repetition),value.view(torch.int16)))
                    del restored
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                saved.clear()
                # Drop loop locals before reading the next trial's live bytes.
                if pool is None:del host
                else:del pieces
                row = dict(mode=mode,repetition=repetition,eight_distinct_roots_all_bits_equal=equal,
                    seconds=seconds,host_before=before,host_after_store=after_store,
                    active_pinned_bytes_for_roots=after_store['active_bytes.current']-before['active_bytes.current'],
                    arena=pool.report() if pool is not None else None)
                report['trials'].append(row)
                report['passed'] = all(x['eight_distinct_roots_all_bits_equal'] for x in report['trials'])
                base.write(args.output/'result.json',report)
    finally:torch.utils.deterministic.fill_uninitialized_memory = old_fill
    signal.alarm(0)


if __name__ == '__main__':main()
