"""Post-initialization timing hooks for the unchanged MTP4/M32/q5 worker."""
import hashlib
import inspect
from pathlib import Path

from inference_adk_qat_mtp_phase_observer import PhaseObserver
from inference_adk_qat_mtp_phase import COUNT
from inference_adk_qat_mtp_query5_worker import MtpQuery5WorkerExtension

RUNNER_SHA = '174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce'


class MtpPhaseWorkerExtension(MtpQuery5WorkerExtension):
    def mtp_phase_capacity(self):
        from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
        runner = self.model_runner
        return dict(max_concurrency_32768=get_max_concurrency_for_kv_cache_config(
            runner.vllm_config, runner.kv_cache_config), num_blocks=runner.kv_cache_config.num_blocks,
            requested_batch=COUNT, group_kernel_block_sizes=list(runner.block_tables.kernel_block_sizes))

    def begin_mtp_phase_profile(self):
        import torch
        runner = self.model_runner
        assert hashlib.sha256(Path(inspect.getfile(type(runner))).read_bytes()).hexdigest() == RUNNER_SHA
        assert not getattr(self, '_mtp_phase_observer', None)
        self._mtp_phase_probe = None

        def probe(inputs, frame):
            if self._mtp_phase_probe is not None or inputs.has_prefill or inputs.num_reqs != COUNT:
                return
            tables = runner.block_tables
            indices = torch.tensor(inputs.idx_mapping_np, device=self.device)
            copied = [table.gpu.index_select(0, indices) for table in tables.block_tables]
            counts = [tables.num_blocks.np[i, inputs.idx_mapping_np].tolist()
                      for i in range(tables.num_kv_cache_groups)]
            self._mtp_phase_probe = dict(frame_index=frame['index'], tensors=copied,
                counts=counts, kernel_block_sizes=list(tables.kernel_block_sizes))
            frame['physical_page_probe_excluded'] = True

        self._mtp_phase_observer = PhaseObserver(runner,
            lambda: torch.cuda.Event(enable_timing=True), on_batch=probe).install()
        return dict(installed=True, fused_selected=runner.speculator.use_fused_multi_step_decode,
            draft_steps=runner.speculator.num_speculative_steps, runner_source_sha256=RUNNER_SHA)

    def end_mtp_phase_profile(self):
        import torch
        from safetensors.torch import save_file
        observer = self._mtp_phase_observer
        observer.restore()
        self._mtp_phase_observer = None
        torch.cuda.synchronize()
        probe = self._mtp_phase_probe
        proof = None
        if probe is not None:
            output = Path('/work/results/physical_pages.safetensors')
            saved = {f'group{i}': tensor.cpu() for i, tensor in enumerate(probe['tensors'])}
            save_file(saved, output)
            output.chmod(0o644)
            groups = []
            for i, tensor in enumerate(saved.values()):
                pages = [set(int(v) for v in row[:count].tolist() if int(v) != 0)
                         for row, count in zip(tensor, probe['counts'][i], strict=True)]
                seen, overlaps = set(), 0
                for page_set in pages:
                    overlaps += len(seen & page_set)
                    seen.update(page_set)
                groups.append(dict(group=i, counts=probe['counts'][i],
                    minimum_nonzero_pages=min(map(len, pages)), overlaps=overlaps,
                    kernel_block_size=probe['kernel_block_sizes'][i]))
            proof = dict(frame_index=probe['frame_index'], groups=groups,
                tensors_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                full_prefix_disjoint=any(g['overlaps'] == 0 and
                    g['minimum_nonzero_pages'] * g['kernel_block_size'] >= 31485 - 512 for g in groups))
        self._mtp_phase_probe = None
        return dict(restored=True, frames=observer.resolve(), physical_pages=proof)
