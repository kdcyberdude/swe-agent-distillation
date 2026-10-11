"""Default-off direct PCIe adapter staging and actor-local CUDA IPC lifetime probe.

Synthetic layer-zero rank32 Q/V tensors; no model, server or training changes.
The donor holds staging storage until the receiver retires its imported view.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import threading

SHAPES = ((32, 5376), (8192, 32), (32, 5376), (4096, 32))
ACTOR = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
LEARNER = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
CAP = 1024 ** 3


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def watchdog():
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    signal.alarm(150)
    def watch():
        while True:
            threading.Event().wait(.2)
            rss = next(int(x.split()[1]) * 1024 for x in
                       Path('/proc/self/status').read_text().splitlines()
                       if x.startswith('VmRSS:'))
            if rss > 3 * CAP:
                os._exit(137)
    threading.Thread(target=watch, daemon=True).start()


def pattern(torch, count, epoch, device):
    return ((torch.arange(count, device=device, dtype=torch.int32) % 19 - 9)
            .to(torch.bfloat16) + epoch * .125)


def receiver(connection):
    os.environ['CUDA_VISIBLE_DEVICES'] = ACTOR
    watchdog()
    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor
    torch.set_num_threads(1)
    require(torch.cuda.device_count() == 1, 'Actor only sees its leased UUID')
    require(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
            == ACTOR.removeprefix('GPU-'), 'Receiver actual physical UUID')
    torch.cuda.set_per_process_memory_fraction(CAP / torch.cuda.get_device_properties(0).total_memory)
    connection.send({'ready': True, 'visible_uuid': ACTOR})
    rows = []
    for epoch in (1, 2):
        require(connection.poll(60), 'Bounded donor metadata wait')
        message = connection.recv()
        require(message['epoch'] == epoch and message['staging_uuid'] == ACTOR,
                'Same physical actor GPU and strictly consecutive epochs')
        args = list(message['rebuild_args'])
        args[6] = 0  # Receiver-local index for the same physical staging GPU.
        imported = rebuild_cuda_tensor(*args)
        require(imported.device == torch.device('cuda:0') and not imported.requires_grad,
                'Read-only inference export on actor-local device')
        owned = imported.clone()
        expected = pattern(torch, imported.numel(), epoch, 'cuda:0')
        require(torch.equal(owned, expected), 'Complete changing-epoch payload equality')
        require(owned.data_ptr() != imported.data_ptr(), 'Actor owns a separate mutable clone')
        # Model managers scale B in-place. Exercise that mutation on owned B only.
        sizes = [a * b for a, b in SHAPES]
        views = list(owned.split(sizes))
        views[1].mul_(2)
        views[3].mul_(2)
        require(torch.equal(imported, expected), 'Actor scaling cannot mutate donor staging')
        torch.cuda.synchronize()
        rows.append({'epoch': epoch, 'all_values_exact': True,
                     'actor_owned_clone': True, 'donor_unchanged_after_B_scaling': True})
        del imported, owned, expected, views, args, message
        gc.collect()
        # ACK follows completion of GPU reads and retirement of all imported views.
        connection.send({'retired_epoch': epoch})
    connection.send({'completed': True, 'epochs': rows,
                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                     'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"training_changed":false}')
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ACTOR + ',' + LEARNER,
            'Root joint lease must expose exactly actor0 and learner2, in that order')
    watchdog()
    import torch
    from torch.multiprocessing.reductions import reduce_tensor
    torch.set_num_threads(1)
    require(torch.cuda.device_count() == 2 and torch.cuda.can_device_access_peer(0, 1)
            and torch.cuda.can_device_access_peer(1, 0), 'Actual bidirectional P2P access')
    require([str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-')
             for i in (0, 1)] == [x.removeprefix('GPU-') for x in (ACTOR, LEARNER)],
            'Producer actual physical UUIDs match the joint lease')
    for device in (0, 1):
        torch.cuda.set_per_process_memory_fraction(CAP / torch.cuda.get_device_properties(device).total_memory, device)
    driver = ctypes.CDLL('libcuda.so.1')
    driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.cuCtxEnablePeerAccess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    driver.cuMemcpyPeerAsync.argtypes = [ctypes.c_uint64, ctypes.c_void_p,
                                       ctypes.c_uint64, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_void_p]
    count = sum(a * b for a, b in SHAPES)
    source = pattern(torch, count, 1, 'cuda:1')
    staging = torch.empty(count, device='cuda:0', dtype=torch.bfloat16)
    contexts = []
    for device in (0, 1):
        with torch.cuda.device(device):
            context = ctypes.c_void_p()
            require(driver.cuCtxGetCurrent(ctypes.byref(context)) == 0 and context.value,
                    'Actual initialized CUDA primary context')
            contexts.append(context)
    with torch.cuda.device(0):
        require(driver.cuCtxEnablePeerAccess(contexts[1], 0) in (0, 704),
                'Driver enables direct access to donor context')
    parent, child = multiprocessing.get_context('spawn').Pipe()
    process = multiprocessing.get_context('spawn').Process(target=receiver, args=(child,))
    process.start()
    child.close()
    try:
        require(parent.poll(60), 'Bounded actor IPC initialization')
        require(parent.recv() == {'ready': True, 'visible_uuid': ACTOR}, 'Actor ready witness')
        for epoch in (1, 2):
            with torch.cuda.device(1):
                source.copy_(pattern(torch, count, epoch, 'cuda:1'))
                ready = torch.cuda.Event()
                ready.record()
            with torch.cuda.device(0):
                stream = torch.cuda.current_stream()
                stream.wait_event(ready)
                code = driver.cuMemcpyPeerAsync(staging.data_ptr(), contexts[0],
                                               source.data_ptr(), contexts[1],
                                               staging.numel() * staging.element_size(),
                                               stream.cuda_stream)
                require(code == 0, 'Explicit driver peer copy succeeds')
                rebuild, metadata = reduce_tensor(staging)
                require(rebuild.__name__ == 'rebuild_cuda_tensor' and metadata[6] == 0,
                        'Actor-local staging export includes CUDA readiness event')
            parent.send({'epoch': epoch, 'staging_uuid': ACTOR, 'rebuild_args': metadata})
            require(parent.poll(60) and parent.recv() == {'retired_epoch': epoch},
                    'No donor reuse until actor GPU reads and IPC views retire')
            require(torch.equal(source, pattern(torch, count, epoch, 'cuda:1')),
                    'Original learner parameters remain unchanged')
        require(parent.poll(20), 'Bounded receiver completion')
        result = parent.recv()
        process.join(20)
        require(process.exitcode == 0 and result['completed'], 'Clean receiver exit')
        del source, staging, metadata, ready
        gc.collect()
        torch.cuda.ipc_collect()
        print(json.dumps({'schema': 'GRPO_direct_peer_staging_actor_local_IPC_probe_v1',
                          'completed': True, 'actor_uuid': ACTOR, 'learner_uuid': LEARNER,
                          'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          'synthetic_shapes': SHAPES, 'bytes_per_epoch': count * 2,
                          'epochs': result, 'direct_API': 'cuMemcpyPeerAsync',
                          'CPU_weight_payload_bytes': 0, 'actor_local_IPC': True,
                          'producer_storage_held_until_receiver_retirement': True,
                          'donor_parameters_unchanged': True,
                          'allocator_cap_per_process_per_device_bytes': CAP,
                          'producer_peak_reserved_bytes': [torch.cuda.max_memory_reserved(i) for i in (0, 1)],
                          'actual_vllm_slot_bound': False, 'full_adapter_qualified': False,
                          'training_or_cycle_gain_qualified': False}), flush=True)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        parent.close()


if __name__ == '__main__':
    main()
