"""Bounded metadata observation of actual eager batches and four local linears."""
import inspect
import json
import os
from pathlib import Path
import re
import stat

import actor93_eager_head_observer_v1 as observer

MAX_RECORDS = 4096
_RECORDS = 0


def identity(config):
    import torch
    from vllm.distributed.parallel_state import get_pp_group
    rank = get_pp_group().rank_in_group
    observer.require(rank in (0, 1, 2), 'Exact eager PP3 geometry rank required')
    value = str(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), 'uuid', ''))
    if not value.startswith('GPU-'): value = 'GPU-' + value
    observer.require(value == config['gpu_uuids'][rank], 'Eager geometry GPU UUID differs')
    return {'pp_rank': rank, 'uuid': value, 'worker_pid': os.getpid(),
        'invocation_id': os.environ.get('INVOCATION_ID')}


def emit(config, record):
    global _RECORDS
    observer.require(_RECORDS < MAX_RECORDS, 'Bounded eager geometry record limit reached')
    output = Path(config['geometry_trace_directory'])
    info = output.lstat()
    observer.require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o700, 'Private eager geometry directory required')
    fd = os.open(output / f"geometry-pp{record['pp_rank']}-{os.getpid()}.jsonl",
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
    _RECORDS += 1


def cpu_values(value):
    return value.tolist() if hasattr(value, 'tolist') else list(value)


def batch_record(batch, scheduler_output, batch_desc):
    return {'kind': 'actual_eager_batch_geometry_v1', 'req_ids': list(batch.req_ids),
        'total_num_scheduled_tokens': int(scheduler_output.total_num_scheduled_tokens),
        'num_scheduled_tokens_by_request': {key: int(value)
            for key, value in scheduler_output.num_scheduled_tokens.items()},
        'num_tokens': int(batch.num_tokens), 'num_tokens_after_padding': int(batch.num_tokens_after_padding),
        'idx_mapping_np': cpu_values(batch.idx_mapping_np),
        'query_start_loc_np': cpu_values(batch.query_start_loc_np),
        'num_computed_tokens_np': cpu_values(batch.num_computed_tokens_np),
        'prefill_len_np': cpu_values(batch.prefill_len_np),
        'num_computed_prefill_tokens_np': cpu_values(batch.num_computed_prefill_tokens_np),
        'is_prefilling_np': cpu_values(batch.is_prefilling_np), 'has_prefill': bool(batch.has_prefill),
        'graph_mode': getattr(batch_desc.cg_mode, 'name', str(batch_desc.cg_mode)),
        'batch_descriptor_num_tokens': int(batch_desc.num_tokens)}


def wrap_prepare_inputs(original, config, config_sha):
    def observed(runner, scheduler_output, *args, **kwargs):
        batch = original(runner, scheduler_output, *args, **kwargs)
        runner._grpo_eager_geometry_batch = None
        if observer.armed(config, config_sha) is None: return batch
        observer.require(len(batch.req_ids) == 1, 'One ordinary eager diagnostic request required')
        descriptor = kwargs.get('batch_desc', args[1] if len(args) > 1 else None)
        observer.require(descriptor is not None, 'Actual eager batch descriptor required')
        record = {**batch_record(batch, scheduler_output, descriptor), **identity(config)}
        observer.require(record['graph_mode'] == 'NONE', 'Eager diagnostic unexpectedly uses a graph')
        runner._grpo_eager_geometry_batch = record
        emit(config, record)
        return batch
    return observed


def projection_hook(runner, name, config):
    def observed(module, args):
        record = getattr(runner, '_grpo_eager_geometry_batch', None)
        if record is None: return None
        value = args[0]
        shape = list(value.shape)
        observer.require(len(shape) >= 2 and shape[-1] > 0, 'Actual eager linear input dimensions required')
        layer = re.search(r'\.layers\.(\d+)\.', name)
        emit(config, {**record, 'kind': 'actual_eager_selected_projection_M_v1',
            'module_name': name, 'local_layer': int(layer.group(1)) if layer else None,
            'input_shape': shape, 'actual_projection_M': value.numel() // shape[-1],
            'input_dtype': str(value.dtype), 'module_type': type(module).__name__,
            'scope': 'First local module of each selected projection family; metadata only, no tensor values'})
        return None
    return observed


def runtime_gate(runner):
    c = runner.vllm_config
    observer.require(c.model_config.enforce_eager is True and c.cache_config.enable_prefix_caching is False
        and c.scheduler_config.max_num_seqs == 1 and c.scheduler_config.max_num_batched_tokens == 2048
        and c.scheduler_config.enable_chunked_prefill is True
        and list(c.compilation_config.custom_ops) == ['none']
        and c.compilation_config.inductor_compile_config.get('emulate_precision_casts') is True,
        'Exact fresh eager/no-prefix/single-sequence2048/chunked/custom-none configuration required')


def wrap_load_model(original, config, config_sha):
    def observed(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        runtime_gate(runner)
        families = ('self_attn.qkv_proj', 'self_attn.o_proj', 'mlp.gate_up_proj', 'mlp.down_proj')
        selected = {}
        for name, module in runner.model.named_modules():
            for family in families:
                if family not in selected and name.endswith(family): selected[family] = (name, module)
        observer.require(set(selected) == set(families), 'Four actual local eager projection families required')
        for name, module in selected.values(): module.register_forward_pre_hook(projection_hook(runner, name, config))
        runner._grpo_eager_geometry_batch = None
        return result
    return observed


def install(config_path):
    config_path = Path(config_path).resolve()
    digest = os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256']
    observer.require(observer.sha(config_path) == digest, 'Exact eager geometry observer config SHA required')
    config = observer.private_json(config_path)
    observer.require(Path(config['geometry_trace_directory']) == config_path.parent.parent / 'geometry_trace',
        'Exact eager geometry output namespace required')
    own = str(Path(__file__).resolve().relative_to(observer.ROOT))
    observer.require(config['source_sha256'].get(own) == observer.sha(__file__), 'Eager geometry ownsource pin required')
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    source = Path(inspect.getsourcefile(GPUModelRunner))
    observer.require(config['source_sha256'].get(str(source.relative_to(observer.ROOT))) == observer.sha(source),
        'Actual staged eager runner source pin required')
    observer.require(not getattr(GPUModelRunner, '_grpo_eager_geometry_installed', False), 'Eager geometry already installed')
    GPUModelRunner.prepare_inputs = wrap_prepare_inputs(GPUModelRunner.prepare_inputs, config, digest)
    GPUModelRunner.load_model = wrap_load_model(GPUModelRunner.load_model, config, digest)
    GPUModelRunner._grpo_eager_geometry_installed = True
