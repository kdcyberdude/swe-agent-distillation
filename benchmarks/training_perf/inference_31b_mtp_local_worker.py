"""Private last-stage local assistant config plus guarded native embedding alias."""
from vllm.config import replace
from vllm.distributed.parallel_state import get_pp_group

import inference_31b_mtp_worker as base
from inference_31b_mtp_local_config import local_draft_config


def create(self):
    group=get_pp_group()
    if group.world_size!=6 or not group.is_last_rank:raise ValueError('Only actual PP6 last stage may build the local assistant')
    draft=local_draft_config(self.vllm_config,replace)
    self._gemma31b_local_draft_config=dict(target_PP=6,draft_PP=draft.parallel_config.pipeline_parallel_size,
        draft_TP=draft.parallel_config.tensor_parallel_size,draft_DP=draft.parallel_config.data_parallel_size,
        actual_global_PP=group.world_size,actual_last_PP=group.is_last_rank,
        forced_attention_backend=draft.attention_config.backend.name,native_validation_not_bypassed=True)
    return draft


base.Gemma4Speculator._create_draft_vllm_config=create


class LocalMtpWorkerExtension(base.MtpWorkerExtension):
    def gemma31b_mtp_witness(self,reset=False):
        row=super().gemma31b_mtp_witness(reset=reset);speculator=self.model_runner.speculator
        row['local_draft_config_hook_installed']=base.Gemma4Speculator._create_draft_vllm_config is create
        row['local_draft_config']=getattr(speculator,'_gemma31b_local_draft_config',None)
        return row
