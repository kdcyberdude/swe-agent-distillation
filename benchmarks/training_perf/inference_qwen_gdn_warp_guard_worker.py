"""Experimental SM120 GDN launch-config guard; original precision/math retained."""
import hashlib
import json
from pathlib import Path

import torch
from vllm.third_party.flash_linear_attention.ops import chunk_delta_h

from inference_qwen_native_snapshot_worker_v3 import NativeSnapshotWorker


SOURCE_SHA256='1b3ad391f939d9443c6b7adb19e57fe381bd5dccea064e8417a4f85b0e713b26'


def tuner():
    value=chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    while not hasattr(value,'configs'):value=value.fn
    return value


def config_row(config):
    return dict(kwargs=dict(config.kwargs),num_warps=config.num_warps,num_stages=config.num_stages)


def restrict(value,arch):
    before=[config_row(c) for c in value.configs]
    if arch==120:
        configs=[c for c in value.configs if c.num_warps==2]
        if not configs or len(configs)==len(value.configs):raise ValueError('Expected original mixed two/four-warp config space')
        value.configs=configs;value.cache.clear()
    elif arch!=89:raise ValueError('Only original SM89/SM120 devices are admitted')
    return dict(arch=arch,applied=arch==120,before=before,after=[config_row(c) for c in value.configs])


class NativeGDNWarpGuardWorker(NativeSnapshotWorker):
    def load_model(self,*,load_dummy_weights=False):
        source=Path(chunk_delta_h.__file__)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:raise ValueError('Native GDN source changed')
        prop=torch.cuda.get_device_properties(self.device);self.gdn_guard=restrict(tuner(),prop.major*10+prop.minor)
        super().load_model(load_dummy_weights=load_dummy_weights)

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        result=super().native_snapshot_report(directory);selected=[dict(key=str(k),config=config_row(v)) for k,v in tuner().cache.items()]
        if not selected or self.gdn_guard['applied'] and any(r['config']['num_warps']!=2 for r in selected):
            raise ValueError('Missing actual guarded native GDN execution/config evidence')
        path=Path(directory)/('gpu-'+result['uuid'])/'report.json';report=json.loads(path.read_text());report.update(native_GDN_warp_guard=dict(self.gdn_guard,selected=selected,
            source_sha256=SOURCE_SHA256,scope='Experimental SM120 restriction to existing two-warp native prefill-h configs, following upstream FLA953. SM89 config space/cache unchanged; no new kernel or precision change. Effect on actual represented-input accuracy, fresh-engine reproducibility, full functional quality and speed remains separately gated. Not Mirage.'))
        path.write_text(json.dumps(report,indent=2)+'\n');return result
