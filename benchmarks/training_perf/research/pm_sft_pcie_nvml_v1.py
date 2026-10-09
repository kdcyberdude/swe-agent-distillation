"""Independent NVML driver-rate observations; no CUDA context or byte integration."""
import json
import threading
import time


class RateObserver:
    def __init__(self, path, uuid):
        self.path, self.uuid = path, uuid
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None

    def start(self):
        import pynvml as nvml
        self.nvml = nvml
        nvml.nvmlInit()
        self.handle = nvml.nvmlDeviceGetHandleByUUID(self.uuid)
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        try:
            with self.path.open('x') as stream:
                while not self.stop_event.wait(.02):
                    before = time.monotonic_ns()
                    rx = self.nvml.nvmlDeviceGetPcieThroughput(self.handle, self.nvml.NVML_PCIE_UTIL_RX_BYTES)
                    tx = self.nvml.nvmlDeviceGetPcieThroughput(self.handle, self.nvml.NVML_PCIE_UTIL_TX_BYTES)
                    row = {'type': 'nvml_pcie_rate', 'uuid': self.uuid,
                           'monotonic_before_ns': before, 'monotonic_after_ns': time.monotonic_ns(),
                           'rx_KB_s': rx, 'tx_KB_s': tx,
                           'negotiated_generation': self.nvml.nvmlDeviceGetCurrPcieLinkGeneration(self.handle),
                           'negotiated_width': self.nvml.nvmlDeviceGetCurrPcieLinkWidth(self.handle),
                           'scope': 'Independent sequential driver20ms rate windows; exact counter window endpoints unavailable; no integrated bytes.'}
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
        except BaseException as error:
            self.error = str(error)

    def stop(self):
        if self.thread is None:
            return
        self.stop_event.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError('NVML observer did not stop within2seconds')
        self.nvml.nvmlShutdown()
        if self.error:
            raise RuntimeError('NVML rate observer failed: ' + self.error)
