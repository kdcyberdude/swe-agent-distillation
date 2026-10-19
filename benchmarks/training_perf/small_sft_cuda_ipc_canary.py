"""Two leased GPUs: exact bidirectional IPC bytes, tail guards and close ordering."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

from small_sft_cuda_ipc import Runtime, Buffers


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
    close_group = dist.new_group([0, 1], backend='gloo', timeout=timedelta(seconds=45))
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/f'rank{rank}.json'
    runtime = Runtime(args.cudart)
    capacity = 32*2**20
    buffers = Buffers(runtime, maximum_bytes=capacity)
    report = dict(rank=rank, physical_GPU=(0, 2)[rank], GPU_UUID=UUIDS[(0, 2)[rank]],
        runtime_sha256=hashlib.sha256(args.cudart.read_bytes()).hexdigest(),
        peer_access=torch.cuda.can_device_access_peer(rank, peer), current_device_before=runtime.device(),
        cases=[], complete=False, cleanup_complete=False,
        scope='Byte/lifetime canary only, 30 full bidirectional transfers of4KiB/1MiB/32MiB. '
              'Raw CUDA allocation counted by cuMemGetAddressRange, 2MiB-aligned. '
              'No attention, throughput, training-quality or MFU qualification; no tensor/model binary.')
    def persist():destination.write_text(json.dumps(report, indent=2)+'\n')
    assert report['peer_access'] and report['current_device_before'] == rank
    peer_handle = None
    try:
        handle = buffers.allocate(capacity)
        handles = [None, None]
        dist.all_gather_object(handles, handle)
        peer_handle = handles[peer]
        mapped = buffers.open(peer_handle)
        report['current_device_after_import'] = runtime.device()
        assert report['current_device_after_import'] == rank
        source_stream = torch.cuda.current_stream(rank)
        stream = torch.cuda.Stream(device=rank)
        report['copy_stream_nondefault'] = stream.cuda_stream != 0
        def finish():
            event = torch.cuda.Event()
            event.record(stream)
            event.synchronize()
        base = (torch.arange(capacity, dtype=torch.int32, device=torch.device('cuda', rank))%251).to(torch.uint8)
        initial = torch.full_like(base, 0xA5)
        received = torch.empty_like(base)
        for step in range(30):
            count = (4096, 2**20, capacity)[step%3]
            source = base[:count]+((31*step+53*rank)%256)
            produced = torch.cuda.Event()
            produced.record(source_stream)
            stream.wait_event(produced)
            runtime.copy(buffers.owned['pointer'], initial.data_ptr(), capacity, stream.cuda_stream)
            finish()
            dist.barrier()  # Both old consumers finished before granting reuse.
            runtime.copy(mapped, source.data_ptr(), count, stream.cuda_stream)
            finish()
            dist.barrier()  # Peer writes completed before either local read.
            if step in (3, 17):time.sleep(.005*(rank+1))
            runtime.copy(received.data_ptr(), buffers.owned['pointer'], capacity, stream.cuda_stream)
            finish()
            expected = base[:count]+((31*step+53*peer)%256)
            exact = torch.equal(received[:count], expected)
            tail_exact = bool(received[count:].eq(0xA5).all())
            report['cases'].append(dict(step=step, bytes=count, exact=exact, tail_exact=tail_exact))
            persist()
            assert exact and tail_exact
            dist.barrier()  # Read-complete credit before the next overwrite.
        report['current_device_after_copies'] = runtime.device()
        report['allocator'] = {key:torch.cuda.memory_stats()[key] for key in
            ('allocated_bytes.all.peak', 'reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms')}
        assert report['allocator']['num_alloc_retries'] == report['allocator']['num_ooms'] == 0
        assert report['allocator']['reserved_bytes.all.peak']+buffers.allocated_peak <= 2*2**30
        report['complete'] = runtime.device() == rank and len(report['cases']) == 30
    except BaseException as error:
        report['failed'] = type(error).__name__+': '+str(error)
        raise
    finally:
        try:
            buffers.close_import()
            closed = [None, None]
            # Independent group: failure in a data-phase barrier cannot be
            # mistaken for permission to free an exported allocation.
            dist.all_gather_object(closed, dict(live_imports=buffers.receipt()['live_imports'],
                peer_handle_sha256=None if peer_handle is None else hashlib.sha256(peer_handle).hexdigest()), group=close_group)
            own_sha = None if buffers.owned is None else hashlib.sha256(buffers.owned['handle']).hexdigest()
            peer_closed = closed[peer]['live_imports'] == 0 and closed[peer]['peer_handle_sha256'] == own_sha
            buffers.free_export(peer_closed=peer_closed)
            report['cleanup_complete'] = buffers.receipt()['allocated_live_bytes'] == buffers.receipt()['live_imports'] == 0
        finally:
            report['IPC'] = buffers.receipt()
            persist()
            dist.destroy_process_group()


if __name__ == '__main__':main()
