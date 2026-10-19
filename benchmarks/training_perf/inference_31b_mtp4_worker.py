"""Bind the explicitly four-draft constructor in this private worker process."""
import inference_31b_mtp_local_worker as local
from inference_31b_mtp4_local_config import local_four_draft_config

local.local_draft_config = local_four_draft_config


class FourDraftWorkerExtension(local.LocalMtpWorkerExtension):
    def gemma31b_mtp_witness(self, reset=False):
        row = super().gemma31b_mtp_witness(reset=reset)
        row['four_draft_config_hook_installed'] = local.local_draft_config is local_four_draft_config
        return row
