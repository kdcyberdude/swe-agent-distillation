"""Read-only native GDN autotuner inventory after an API-identified head probe."""
import hashlib
import importlib
import json
from pathlib import Path

import torch
from triton.runtime.autotuner import Autotuner

from inference_qwen_native_snapshot_worker_v3 import NativeSnapshotWorker


def inventory():
    rows=[]
    for name in ('chunk_delta_h','chunk_o','chunk_scaled_dot_kkt','solve_tril','wy_fast'):
        module=importlib.import_module('vllm.third_party.flash_linear_attention.ops.'+name)
        source=Path(module.__file__);seen=set();kernels=[]
        for label,value in vars(module).items():
            if not (label.startswith('chunk_') or 'kernel' in label):continue
            for _ in range(12):
                if isinstance(value,Autotuner):break
                value=getattr(value,'fn',None)
                if value is None:break
            if not isinstance(value,Autotuner) or id(value) in seen:continue
            seen.add(id(value))
            def config(c):return dict(kwargs=dict(c.kwargs),num_warps=c.num_warps,num_stages=c.num_stages)
            kernels.append(dict(name=label,configs=[config(c) for c in value.configs],selected=[dict(key=str(k),config=config(v)) for k,v in value.cache.items()]))
        rows.append(dict(module=module.__name__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),kernels=kernels))
    return rows


class NativeConfigSnapshotWorker(NativeSnapshotWorker):
    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        result=super().native_snapshot_report(directory);path=Path(directory)/('gpu-'+result['uuid'])/'report.json';report=json.loads(path.read_text())
        report.update(native_GDN_autotuner_inventory=inventory(),autotuner_inventory_scope='Read-only configs/selected cache after native request; no guards, cache invalidation, forward patches or new arithmetic. Keys include dtype/scalar contracts, not proofs of identical inputs. Head API identity and actual hardware rank checks remain binding.')
        path.write_text(json.dumps(report,indent=2)+'\n');return result
