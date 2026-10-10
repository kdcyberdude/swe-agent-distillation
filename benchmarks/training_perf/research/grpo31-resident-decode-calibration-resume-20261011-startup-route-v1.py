"""Default-off, metadata-only fresh ACTING startup hook; no actor launch or tensor read."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
RUNNER = ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
RUNNER_SHA = '84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc'
NATIVE_CLASS = 'vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel'
SCHEME_CLASS = 'vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16'
ENV = 'GRPO31_RESIDENT_DECODE_STARTUP_ADMISSION'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def class_name(value):
    return type(value).__module__ + '.' + type(value).__name__


def tensor_metadata(value):
    # No .cpu/.numpy/.clone/content/hash or CUDA synchronization/allocation.
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                device_type=value.device.type, device_index=value.device.index,
                bytes=value.numel() * value.element_size(), data_ptr=value.data_ptr(),
                requires_grad=value.requires_grad)


def startup_witness(runner):
    """Return bounded actual object metadata; root must separately close ownership/source."""
    admission = os.environ.get(ENV)
    if not admission:
        return None
    path = Path(admission)
    require(path.is_absolute() and path.is_file() and not path.is_symlink()
            and path.stat().st_size <= 65536, 'Absolute bounded startup authority')
    plan = json.loads(path.read_bytes())
    require(plan['schema'] == 'grpo31_resident_decode_startup_admission_v1'
            and plan['root_authorized_once'] is True and plan['diagnostic_only'] is True
            and plan['policy_version'] == 'base' and plan['selected_layer'] == 5,
            'Explicit fresh original BASE startup only')
    cfg = runner.vllm_config
    require(cfg.parallel_config.pipeline_parallel_size == 1
            and cfg.parallel_config.tensor_parallel_size == 1
            and cfg.model_config.max_model_len == 32768
            and Path(cfg.model_config.model).resolve() == (ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct').resolve()
            and not runner.lora_manager.list_adapters(), 'Original ACTING PP1/TP1 BASE model')
    text = runner.model.language_model.model
    require((text.start_layer, text.end_layer, len(text.layers)) == (0, 60, 60),
            'Resident full text partition')
    mlp = text.layers[5].mlp
    rows = []
    for name, N, K in [('gate_up_proj', 43008, 5376), ('down_proj', 5376, 21504)]:
        wrapped = getattr(mlp, name)
        layer = getattr(wrapped, 'base_layer', wrapped)
        scheme = layer.scheme
        kernel = scheme.kernel
        require(class_name(scheme) == SCHEME_CLASS and class_name(kernel) == NATIVE_CLASS
                and (scheme.num_bits, scheme.group_size, scheme.symmetric) == (4, 32, True)
                and tuple(kernel.config.partition_weight_shape) == (K, N),
                'Actual resident serving native Marlin object/shape')
        q = tensor_metadata(getattr(layer, kernel.w_q_name))
        scales = tensor_metadata(getattr(layer, kernel.w_s_name))
        workspace = tensor_metadata(kernel.workspace)
        require(q['shape'] == [K // 16, N * 2] and q['dtype'] == 'torch.int32'
                and scales['shape'] == [K // 32, N] and scales['dtype'] == 'torch.bfloat16'
                and q['device_type'] == scales['device_type'] == workspace['device_type'] == 'cuda'
                and workspace['dtype'] == 'torch.int32' and q['bytes'] + scales['bytes'] == N * K * 9 // 16
                and not q['requires_grad'] and not scales['requires_grad'],
                'Actual prepared resident W4/BF16 geometry')
        rows.append(dict(name=name, N=N, K=K, wrapper_class=class_name(wrapped),
                         scheme_class=class_name(scheme), native_kernel_class=class_name(kernel),
                         prepared_q=q, prepared_scales=scales, reusable_workspace=workspace))
    module = sys.modules.get('vllm._C_stable_libtorch')
    require(module is not None, 'Actually imported stable native library')
    library = Path(module.__file__).resolve()
    info = library.stat()
    require(str(library) == plan['root_native_library']['path']
            and [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] == plan['root_native_library']['stat']
            and len(plan['root_native_library']['sha256']) == 64
            and all(c in '0123456789abcdef' for c in plan['root_native_library']['sha256']),
            'Root separately hashed exact stable native library stat')
    mappings = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5] == str(library):
            device = fields[3].split(':')
            require(int(fields[4]) == info.st_ino
                    and (int(device[0], 16), int(device[1], 16)) == (os.major(info.st_dev), os.minor(info.st_dev)),
                    'Actual process native-library mapped inode/device')
            mappings.append(dict(address=fields[0], permissions=fields[1], offset=fields[2]))
    require(mappings, 'Actual native library process mapping')
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    record = dict(schema='grpo31_resident_decode_actual_startup_metadata_v1',
                  pid=os.getpid(), start_ticks=int(fields[19]),
                  invocation_id=os.environ.get('INVOCATION_ID'),
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  cgroup=Path('/proc/self/cgroup').read_text(),
                  declared_CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  actual_GPU_UUID_owner_join_verified=False,
                  policy_version='base', selected_layer=5, projections=rows,
                  native_library=dict(path=str(library), stat=plan['root_native_library']['stat'],
                                      root_digest=plan['root_native_library']['sha256'], mappings=mappings),
                  first_actual_M1_input_or_output_captured=False, full_resident_weight_equivalence_verified=False,
                  serving_M1_calibration_eligible=False)
    require(len(json.dumps(record).encode()) <= 65536, 'Bounded startup metadata result')
    return record


def private_runner_tree():
    """One companion call after the unchanged resident witness, in a new private source."""
    raw = RUNNER.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RUNNER_SHA, 'Exact original staged runner')
    original = ast.parse(raw, filename=str(RUNNER))
    tree = copy.deepcopy(original)
    matches = 0
    statement = 'self._grpo31_resident_decode_startup_metadata = _resident_decode_startup_witness(self)'
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for index, child in enumerate(node.body):
                if ast.unparse(child) == 'after_model_load(self)':
                    node.body.insert(index + 1, ast.parse(statement).body[0])
                    matches += 1
                    break
    require(matches == 1, 'One existing actual post-LoRA resident startup seam')
    inverse = copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node, ast.If):
            node.body = [item for item in node.body if ast.unparse(item) != statement]
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False),
            'Whole original runner inverse')
    return ast.fix_missing_locations(tree)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(dict(status='DEFAULT_OFF_STARTUP_SOURCE_ONLY', actor_launches=0,
                          framework_imports=0, GPU_calls=0, serving_M1_fixture_available=False)))


if __name__ == '__main__':
    main()
