"""Known pinned-host copy payloads and independent NVML rate observations."""
import argparse
import json
import os
import sys
import threading
import time

UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
BUFFER_BYTES = 256 * 1024**2
PHASES = [(direction, size, seconds) for direction in ('H2D', 'D2H') for size, seconds in ((512, .5), (4096, .5), (BUFFER_BYTES, 2.))]
LOCK = threading.Lock()


def emit(kind, **fields):
    with LOCK:
        print(json.dumps({'type': kind, **fields}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    assert sum(seconds for _, _, seconds in PHASES) + 2.5 < 30
    if args.self_test:
        assert len(PHASES) == 6 and all(size <= BUFFER_BYTES for _, size, _ in PHASES)
        emit('self_test', status='PASS', gpu_calls=0, phases=PHASES, GPU_buffer_bytes=BUFFER_BYTES,
             pinned_CPU_buffer_bytes=2 * BUFFER_BYTES, payload_is_measured_PCIe_bytes=False)
        return
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == UUID
    import torch
    import pynvml as nvml
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    source = torch.full((BUFFER_BYTES,), 61, dtype=torch.uint8, pin_memory=True)
    destination = torch.empty_like(source, pin_memory=True)
    device = torch.empty((BUFFER_BYTES,), dtype=torch.uint8, device='cuda')
    device.copy_(source, non_blocking=True); destination.copy_(device, non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(source, destination)
    emit('workload_ready', pid=os.getpid(), uuid=UUID, physical_gpu=2, phases=PHASES,
         GPU_buffer_bytes=BUFFER_BYTES, pinned_CPU_buffer_bytes=2 * BUFFER_BYTES,
         allocator_cap_bytes=1024**3, torch_version=torch.__version__, cuda_runtime=torch.version.cuda,
         scope='Pinned uint8 H2D/D2H calibration only; known memcpy payload is not physical PCIe wire traffic.')
    assert sys.stdin.readline().strip() == 'go'
    nvml.nvmlInit(); handle = nvml.nvmlDeviceGetHandleByUUID(UUID)
    stop = threading.Event(); began = time.monotonic(); peak_memory = [0]
    def sampler():
        while not stop.wait(.02):
            peak_memory[0] = max(peak_memory[0], nvml.nvmlDeviceGetMemoryInfo(handle).used)
            if peak_memory[0] > 3 * 1024**3 or time.monotonic() - began > 30:
                os._exit(86)
            before = time.monotonic_ns()
            rx = nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_RX_BYTES)
            tx = nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_TX_BYTES)
            emit('nvml_pcie_rate', monotonic_before_ns=before, monotonic_after_ns=time.monotonic_ns(),
                 rx_KB_s=rx, tx_KB_s=tx, negotiated_generation=nvml.nvmlDeviceGetCurrPcieLinkGeneration(handle), negotiated_width=nvml.nvmlDeviceGetCurrPcieLinkWidth(handle), scope='Each query reports a driver20ms rate window; exact counter window boundaries and cumulative bytes are unavailable. Sequential RX/TX windows need not align.')
    thread = threading.Thread(target=sampler, daemon=True); thread.start()
    phases = []
    try:
        emit('workload_released', monotonic_ns=time.monotonic_ns(), realtime_ns=time.time_ns())
        time.sleep(1)
        for name in ('idle_before',):
            start = time.monotonic_ns(); time.sleep(.5)
            emit('idle_phase', name=name, start_monotonic_ns=start, end_monotonic_ns=time.monotonic_ns())
        for index, (direction, size, seconds) in enumerate(PHASES):
            if index == 3:
                start = time.monotonic_ns(); time.sleep(.5)
                emit('idle_phase', name='idle_between', start_monotonic_ns=start, end_monotonic_ns=time.monotonic_ns())
            target, incoming = (device[:size], source[:size]) if direction == 'H2D' else (destination[:size], device[:size])
            count = 0; start = time.monotonic_ns()
            while time.monotonic_ns() < start + int(seconds * 1e9):
                target.copy_(incoming, non_blocking=True)
                torch.cuda.synchronize()
                count += 1
            end = time.monotonic_ns()
            phase = {'index': index, 'direction': direction, 'payload_bytes_per_copy': size,
                     'completed_copies': count, 'known_completed_payload_bytes': size * count,
                     'start_monotonic_ns': start, 'end_monotonic_ns': end,
                     'scope': 'Host launch through synchronized completion; includes API/launch/CPU waits. PM uses only complete contained sample intervals, so this full-phase payload is a calibration witness, not an exact contained-PM-byte reference.'}
            phases.append(phase); emit('copy_phase', **phase)
        start = time.monotonic_ns(); time.sleep(.5)
        emit('idle_phase', name='idle_after', start_monotonic_ns=start, end_monotonic_ns=time.monotonic_ns())
        assert torch.equal(source, destination)
        emit('workload_done', phases=phases, host_roundtrip_bytes_exact=True,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             peak_NVML_total_bytes=peak_memory[0], active_lifetime_seconds=time.monotonic() - began,
             whole_training_pcie_gb_s=None, whole_update_dram_gb_s=None, six_gpu_training_dram_gb_s=None)
    finally:
        stop.set(); thread.join(); nvml.nvmlShutdown()


if __name__ == '__main__':
    main()
