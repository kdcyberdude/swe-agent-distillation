"""200ms board telemetry with explicit cumulative-energy query brackets."""
import csv
import threading
import time

import pynvml as nv


class Sampler:
    def __init__(self, path, uuids):
        nv.nvmlInit()
        self.path, self.stop, self.error = path, threading.Event(), None
        self.handles = [(uuid, nv.nvmlDeviceGetHandleByUUID(uuid)) for uuid in uuids]
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            with self.path.open('x', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('uuid', 'monotonic_seconds', 'board_power_watts',
                    'energy_before_monotonic', 'energy_after_monotonic', 'energy_millijoules', 'vram_used_bytes'))
                while not self.stop.is_set():
                    for uuid, handle in self.handles:
                        before = time.monotonic()
                        energy = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                        after = time.monotonic()
                        power = nv.nvmlDeviceGetPowerUsage(handle)/1000
                        stamp = time.monotonic()
                        memory = nv.nvmlDeviceGetMemoryInfo(handle).used
                        writer.writerow((uuid, stamp, power, before, after, energy, memory))
                    stream.flush()
                    self.stop.wait(.2)
        except BaseException as error:
            self.error = error

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive() or self.error:
            raise RuntimeError('Board sampler failed: '+str(self.error))
