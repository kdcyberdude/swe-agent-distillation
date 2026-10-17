"""Read-only collective RPC for native E2B workers; no execution overrides."""
import json
import os
from pathlib import Path


def lineage(pid, proc=Path('/proc')):
    rows=[]
    while pid and len(rows)<16:
        folder=proc/str(pid)
        status=dict(line.split(':',1) for line in (folder/'status').read_text().splitlines() if ':' in line)
        title=(folder/'cmdline').read_bytes().split(b'\0',1)[0].decode(errors='replace')
        parent=int(status['PPid']);rows.append(dict(pid=pid,parent_pid=parent,title=title))
        if parent==pid:raise ValueError('Cyclic process ancestry')
        pid=parent
    return rows


class E2BNativeIdentity:
    def e2b_native_identity(self):
        import torch
        parallel=self.parallel_config;model=self.model_config;cache=self.cache_config
        row=dict(uuid='GPU-'+str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid).removeprefix('GPU-'),
            pid=os.getpid(),lineage=lineage(os.getpid()),worker_class=type(self).__name__,worker_module=type(self).__module__,
            tensor_parallel=parallel.tensor_parallel_size,pipeline_parallel=parallel.pipeline_parallel_size,
            data_parallel=parallel.data_parallel_size,data_parallel_rank=parallel.data_parallel_rank,
            dtype=str(model.dtype),quantization=model.quantization,context_length=model.max_model_len,
            seed=model.seed,enforce_eager=model.enforce_eager,cache_dtype=cache.cache_dtype,
            prefix_caching=cache.enable_prefix_caching,fast_prefill=cache.kv_sharing_fast_prefill)
        folder=Path(os.environ['ADK_NATIVE_IDENTITY_DIR']);folder.mkdir(parents=True,exist_ok=True)
        (folder/(row['uuid']+'.json')).write_text(json.dumps(row,indent=2)+'\n')
        return row
