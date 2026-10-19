"""Native-only sampling-state capture after original model graph initialization."""
import hashlib
import json
from pathlib import Path

from inference_adk_qat_mtp_phase_worker import MtpPhaseWorkerExtension
from inference_adk_qat_mtp_sampling_observer import SamplingObserver, MAX_FRAMES

MAX_BYTES = 1536 * 2**20


class MtpSamplingWorkerExtension(MtpPhaseWorkerExtension):
    def begin_mtp_phase_profile(self):
        result = super().begin_mtp_phase_profile()
        self._sampling_bytes = 0

        def copy_tensor(value):
            size = value.numel() * value.element_size()
            if self._sampling_bytes + size > MAX_BYTES:
                raise RuntimeError('Declared native sampling capture byte limit exceeded')
            self._sampling_bytes += size
            return value.detach().clone()

        self._sampling_observer = SamplingObserver(
            self.model_runner, self._mtp_phase_observer, copy_tensor).install()
        result.update(native_sampling_capture=True, maximum_frames=MAX_FRAMES,
                      maximum_capture_bytes=MAX_BYTES, includes_partial_admission=True)
        return result

    def end_mtp_phase_profile(self):
        from safetensors.torch import save_file
        # Parent restores every patch and performs its one final synchronization.
        result = super().end_mtp_phase_profile()
        output = Path('/work/results')
        records = []
        for record in self._sampling_observer.records:
            tensors = {name: tensor.cpu().contiguous() for name, tensor in record['tensors'].items()}
            path = output / f'native_sampling_frame_{record["index"]:02}.safetensors'
            save_file(tensors, path)
            path.chmod(0o644)
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            records.append({**{k:v for k,v in record.items() if k != 'tensors'},
                'file':path.name, 'sha256':digest, 'bytes':path.stat().st_size,
                'tensors':{name:dict(shape=list(t.shape), dtype=str(t.dtype)) for name,t in tensors.items()}})
        result['native_sampling'] = dict(records=records, captured_bytes=self._sampling_bytes,
            limit_bytes=MAX_BYTES, full_tensors_remain_on_Alex=True,
            scope='First six native sample calls, including partial admission. GPU clones only; '
                  'native inputs/outputs and arithmetic unchanged. Target logits are before '
                  'sampling parameters; draft logits are the cached verifier inputs. '
                  'All timing and MFU from this diagnostic are unqualified.')
        (output / 'native_sampling.json').write_text(json.dumps(result['native_sampling'], indent=2) + '\n')
        self._sampling_observer = None
        return result
