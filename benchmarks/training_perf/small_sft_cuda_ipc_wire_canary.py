"""Two leased GPUs: queued bidirectional IPC transfers with one receive slot."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

from small_sft_cuda_ipc import Runtime
from small_sft_cuda_ipc_wire import Wire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cudart', type=Path, required=True)
    args = parser.parse_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in (0, 2)]
    assert os.environ['WORLD_SIZE'] == '2'
    rank = int(os.environ['LOCAL_RANK'])
    peer = 1-rank
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(rank).total_memory)
    dist.init_process_group('gloo', timeout=timedelta(seconds=15))
    group = dist.new_group([0, 1], backend='gloo', timeout=timedelta(seconds=15))
    close_group = dist.new_group([0, 1], backend='gloo', timeout=timedelta(seconds=45))
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/f'rank{rank}.json'
    runtime = Runtime(args.cudart)
    capacity = 32*2**20
    report = dict(rank=rank, physical_GPU=(0, 2)[rank], GPU_UUID=UUIDS[(0, 2)[rank]],
        runtime_sha256=hashlib.sha256(args.cudart.read_bytes()).hexdigest(),
        peer_access=torch.cuda.can_device_access_peer(rank, peer), current_device_before=runtime.device(),
        cases=[], complete=False, cleanup_complete=False,
        scope='Asynchronous transport canary only: 30 bidirectional4KiB/1MiB/32MiB transfers, '
              'three receives queued before sends, varied patterns and destination tail guards. '
              'One32MiB raw IPC receive slot per GPU; CPU Gloo only16byte Ready/Done. '
              'No attention, throughput, training quality or MFU qualification; no tensor/model binary.')
    def persist():destination.write_text(json.dumps(report, indent=2)+'\n')
    assert report['peer_access'] and runtime.device() == rank
    wire = None
    try:
        wire = Wire(torch, dist, group, close_group, device=rank, peer=peer, capacity=capacity, runtime=runtime)
        report['current_device_after_import'] = runtime.device()
        report['copy_streams_nondefault'] = all(stream.cuda_stream != 0 for stream in (wire.send_stream, wire.recv_stream))
        assert report['current_device_after_import'] == rank and report['copy_streams_nondefault']
        base = (torch.arange(capacity, dtype=torch.int32, device=torch.device('cuda', rank))%251).to(torch.uint8)
        sizes = (4096, 2**20, capacity)
        for batch in range(10):
            def salt(owner, index):return (31*(batch*3+index)+53*owner)%256
            sources = [base[:size]+salt(rank, index) for index, size in enumerate(sizes)]
            backings = [torch.full((size+64,), 0xA5, dtype=torch.uint8, device=base.device) for size in sizes]
            receives = [wire.receive(value[:size]) for value, size in zip(backings, sizes)]
            if batch in (1, 5):time.sleep(.005*(rank+1))
            sends = [wire.send(value) for value in sources]
            for request in receives+sends:assert request.wait()
            for index, (backing, size) in enumerate(zip(backings, sizes)):
                exact = torch.equal(backing[:size], base[:size]+salt(peer, index))
                tail_exact = bool(backing[size:].eq(0xA5).all())
                report['cases'].append(dict(step=batch*3+index, bytes=size, exact=exact, tail_exact=tail_exact))
                assert exact and tail_exact
            persist()
            dist.barrier()
        report['current_device_after_copies'] = runtime.device()
        report['allocator'] = {key:torch.cuda.memory_stats()[key] for key in
            ('allocated_bytes.all.peak', 'reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms')}
        assert report['allocator']['num_alloc_retries'] == report['allocator']['num_ooms'] == 0
        assert report['allocator']['reserved_bytes.all.peak']+wire.buffers.allocated_peak <= 2*2**30
        report['complete'] = runtime.device() == rank and len(report['cases']) == 30
    except BaseException as error:
        report['failed'] = type(error).__name__+': '+str(error)
        raise
    finally:
        try:
            if wire is not None:
                wire.close()
                receipt = wire.receipt()
                assert receipt['sends'] == receipt['receives'] == receipt['completed_sends'] == receipt['completed_receives'] == 30
                assert receipt['CPU_control_sends'] == receipt['CPU_control_receives'] == 60
                assert receipt['CPU_control_bytes_sent'] == receipt['CPU_control_bytes_received'] == 960
                assert receipt['direct_peer_bytes'] == receipt['local_D2D_bytes'] == 10*sum((4096, 2**20, capacity))
                report['cleanup_complete'] = receipt['progress_workers_closed'] and receipt['IPC']['allocated_live_bytes'] == receipt['IPC']['live_imports'] == 0
        finally:
            report['wire'] = None if wire is None else wire.receipt()
            persist()
            dist.destroy_process_group()


if __name__ == '__main__':main()
