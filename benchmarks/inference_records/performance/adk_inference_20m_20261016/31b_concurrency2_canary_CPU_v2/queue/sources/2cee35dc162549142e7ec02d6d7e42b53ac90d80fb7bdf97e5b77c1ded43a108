"""Per-GPU sampled board telemetry; PCIe rates are NVML samples, not bus counters."""
import csv
from datetime import datetime, timezone
import threading
import time

import pynvml as nv


class Sampler:
    def __init__(self, path, uuids):
        nv.nvmlInit()
        self.handles = [(u, nv.nvmlDeviceGetHandleByUUID(u)) for u in uuids]
        self.path, self.stop = path, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        with self.path.open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["utc", "monotonic_seconds", "uuid", "board_power_watts", "energy_millijoules",
                "gpu_busy_pct", "memory_busy_pct", "vram_used_bytes", "sm_clock_mhz", "memory_clock_mhz",
                "temperature_c", "pcie_generation", "pcie_lanes", "pcie_rx_nvml_kb_s", "pcie_tx_nvml_kb_s"])
            def read(call, *args):
                try:
                    return call(*args)
                except nv.NVMLError:
                    return None
            while not self.stop.is_set():
                for uuid, handle in self.handles:
                    util = read(nv.nvmlDeviceGetUtilizationRates, handle)
                    memory = read(nv.nvmlDeviceGetMemoryInfo, handle)
                    power = read(nv.nvmlDeviceGetPowerUsage, handle)
                    writer.writerow([datetime.now(timezone.utc).isoformat(), time.perf_counter(), uuid,
                        power / 1000 if power is not None else None,
                        read(nv.nvmlDeviceGetTotalEnergyConsumption, handle),
                        util.gpu if util else None, util.memory if util else None, memory.used if memory else None,
                        read(nv.nvmlDeviceGetClockInfo, handle, nv.NVML_CLOCK_SM),
                        read(nv.nvmlDeviceGetClockInfo, handle, nv.NVML_CLOCK_MEM),
                        read(nv.nvmlDeviceGetTemperature, handle, nv.NVML_TEMPERATURE_GPU),
                        read(nv.nvmlDeviceGetCurrPcieLinkGeneration, handle), read(nv.nvmlDeviceGetCurrPcieLinkWidth, handle),
                        read(nv.nvmlDeviceGetPcieThroughput, handle, nv.NVML_PCIE_UTIL_RX_BYTES),
                        read(nv.nvmlDeviceGetPcieThroughput, handle, nv.NVML_PCIE_UTIL_TX_BYTES)])
                file.flush()
                self.stop.wait(.2)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
