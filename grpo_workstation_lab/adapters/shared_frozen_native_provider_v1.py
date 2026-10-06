"""Unwired shared frozen byte providers/build helpers; no execution on import.

ROOT must source-qualify the creator, immutable layout/receipt and owned runtime.
The helpers never publish a production checkpoint or qualify gradients/capacity.
"""
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import weakref

import torch
import qat_actor_native_marlin_linear_v4 as native

ROOT = Path(__file__).resolve().parents[2]
DENSE_BYTES, PACKED_BYTES = 58573455360, 16535715840
GET_SEALS, REQUIRED_SEALS = getattr(fcntl, 'F_GET_SEALS', 1034), 15


def require(value, message):
    if not value: raise ValueError(message)


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''): digest.update(chunk)
    return digest.hexdigest()


def _group_key(spec): return '|'.join(spec['group_stems'])


def layout_from_original_specs(specs, header):
    """Only original410 selected physical parameters and unique240 native groups."""
    require(len(specs) == 410, 'Original410 parameter specs required')
    descriptors, layout, groups, offsets = {}, {}, {}, {'dense': 0, 'packed': 0}
    for name, spec in specs.items():
        n, k = spec['shape']; stem = spec['stem']
        require(name.startswith('text_model.layers.') and name.endswith('.weight')
            and stem == 'model.language_model.' + name.removeprefix('text_model.').removesuffix('.weight').removesuffix('.base_layer')
            and Path(spec['path']).resolve() == native.BASE / 'model.safetensors'
            and n > 0 and n % 64 == 0 and k > 0 and k % 64 == 0
            and header[stem + '.weight_packed']['shape'] == [n, k // 8]
            and header[stem + '.weight_packed']['dtype'] == 'I32'
            and header[stem + '.weight_scale']['shape'] == [n, k // 32]
            and header[stem + '.weight_scale']['dtype'] == 'BF16', 'Original packed projection header differs')
        size = n * k * 2
        layout[name] = ('dense', offsets['dense'], size)
        descriptors[name] = {'dtype': 'bfloat16', 'shape': [n, k], 'stride': [k, 1], 'spec': spec}
        offsets['dense'] += size
        key = _group_key(spec)
        if key in groups:
            require(groups[key]['group_shape'] == spec['group_shape']
                and groups[key]['checkpoint_stat'] == spec['checkpoint_stat'], 'Original fused group metadata differs')
            continue
        gn, gk = spec['group_shape']
        require(gk == k and gn == sum(header[item + '.weight_packed']['shape'][0] for item in spec['group_stems'])
            and all(header[item + '.weight_packed']['shape'][1] == gk // 8 for item in spec['group_stems']),
            'Original fused q/k/v or gate/up group dimensions differ')
        groups[key] = spec
        for suffix, dtype, shape, unit in (('q', 'int32', [gk // 16, gn * 2], 4),
                ('scales', 'bfloat16', [gk // 32, gn], 2)):
            label = key + '::' + suffix; size = shape[0] * shape[1] * unit
            layout[label] = ('packed', offsets['packed'], size)
            descriptors[label] = {'dtype': dtype, 'shape': shape, 'stride': [shape[1], 1]}
            offsets['packed'] += size
    require(len(groups) == 240 and offsets == {'dense': DENSE_BYTES, 'packed': PACKED_BYTES},
        'Exact unique410 dense and240 original prepared region sizes required')
    return {'lengths': offsets, 'layout': layout, 'descriptors': descriptors, 'groups': groups,
        'specs': specs, 'actual_source_bytes_verified': False, 'production_admission': False}


def _tensor(view, descriptor):
    # torch.frombuffer cannot mark a Tensor readonly. The mapping/seals enforce
    # immutable bytes; callers must never run in-place Tensor writes on views.
    dtype = {'bfloat16': torch.bfloat16, 'int32': torch.int32}[descriptor['dtype']]
    value = torch.frombuffer(view, dtype=dtype).reshape(descriptor['shape'])
    require(tuple(value.stride()) == tuple(descriptor['stride']) and value.is_contiguous(), 'Exact shared tensor layout required')
    return value


def _checked_plan(plan):
    # JSON converts the original spec tuples to lists. Restore only those exact
    # known native fields before the original cache builds its hashable keys.
    specs = {name: {**spec, **{key: tuple(spec[key]) for key in
        ('shape', 'group_shape', 'group_stems', 'checkpoint_stat', 'output_slice')}}
        for name, spec in plan['specs'].items()}
    header = native.checkpoint_header(native.BASE / 'model.safetensors')
    expected = layout_from_original_specs(specs, header)
    require(json.dumps(expected, sort_keys=True) == json.dumps(plan, sort_keys=True)
        and all(native.checkpoint_stat(spec['path']) == spec['checkpoint_stat'] for spec in specs.values()),
        'Exact current original header/stat/spec-derived complete plan required')
    return expected


def _hash_tensor(value):
    require(value.device.type == 'cpu' and value.is_contiguous(), 'Contiguous CPU bytes required')
    return hashlib.sha256(memoryview(value.view(torch.uint8).numpy())).hexdigest()


def _copy_creator(backing, plan, name, value):
    descriptor = plan['descriptors'][name]
    view = backing.creator_view(name)
    target = _tensor(view, descriptor)
    require(value.device.type == 'cpu' and value.dtype == target.dtype
        and tuple(value.shape) == tuple(target.shape) and tuple(value.stride()) == tuple(target.stride()),
        'Original creator tensor bytes/layout differ')
    target.copy_(value)
    digest = _hash_tensor(value)
    require(_hash_tensor(target) == digest, 'Shared creator copied bytes differ')
    del target; view.release(); del view
    return digest


def build_dense_creator(backing, plan, base):
    """One-projection original packed decompress then BF16; never called here."""
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    base = Path(base); require(base.resolve() == native.BASE.resolve(), 'Only original local base supported')
    plan = _checked_plan(plan)
    scheme = QuantizationConfig.model_validate(json.loads((base / 'config.json').read_text())['quantization_config']).config_groups['group_0']
    require(scheme.weights.num_bits == 4 and scheme.weights.group_size == 32 and scheme.weights.symmetric,
        'Original symmetric group32 scheme required')
    hashes = {}
    with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as reader:
        for name, spec in plan['specs'].items():
            require(native.checkpoint_stat(spec['path']) == tuple(spec['checkpoint_stat']), 'Original checkpoint stat changed')
            stem = spec['stem']
            packed = {key: reader.get_tensor(stem + '.' + key) for key in ('weight_packed', 'weight_scale', 'weight_shape')}
            value = PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(dtype=torch.bfloat16)
            del packed
            hashes[name] = _copy_creator(backing, plan, name, value)
            del value
    return {'phase': 'original410_dense_decompress_BF16_copied', 'tensor_sha256': hashes,
        'production_admission': False, 'capacity_or_gradient_or_speed_qualified': False}


def require_owner(owner):
    pid = owner['main_pid']; proc = Path('/proc') / str(pid)
    require(type(pid) is int and pid > 1
        and int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]) == owner['main_start_ticks']
        and (proc / 'cgroup').read_text().strip() == Path('/proc/self/cgroup').read_text().strip() == '0::' + owner['control_group']
        and os.environ.get('INVOCATION_ID') == owner['invocation_id']
        and f"INVOCATION_ID={owner['invocation_id']}".encode() in (proc / 'environ').read_bytes().split(b'\0')
        and [part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part] == owner['cmdline'],
        'Exact live owned creator PID/start/cgroup/invocation/argv required')


def _require_gpu_builder(manifest, owner, device, admission_link, builder_link):
    require_owner(owner)
    artifact = Path(manifest['resource_request']['artifact_root'])
    require(artifact.parent == ROOT / 'grpo_workstation_lab/experiments'
        and json.loads((artifact / 'manifest.json').read_text()) == manifest
        and json.loads((artifact / 'parent_owned_v1.json').read_text()) == owner,
        'Passed builder inputs must match exact saved parent records')
    admission_path = artifact / 'parent_admission_v1.json'
    require(Path(admission_link['path']) == admission_path and _file_sha(admission_path) == admission_link['sha256'],
        'Explicit original parent admission path/SHA required')
    admission = json.loads(admission_path.read_text())
    require(admission['root_authorized_once'] is True
        and admission['manifest_sha256'] == _file_sha(artifact / 'manifest.json')
        and admission['production_admission'] is False and admission['input_consumption'] is False,
        'Exact ROOT-owned parent admission and manifest SHA required')
    require(admission['source_sha256'] == manifest['source_sha256'], 'ROOT builder admission source closure differs')
    require(manifest['source_sha256'][str(Path(__file__).resolve().relative_to(ROOT))] == _file_sha(__file__),
        'Truthful provider source identity must be in owned admission')
    for relative, digest in manifest['source_sha256'].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT) and not (path.suffix == '.safetensors' and path.name.startswith('model')),
            'Source admission must not hash base model payloads')
        require(_file_sha(path) == digest, 'ROOT builder source differs: ' + relative)
    require(manifest['shared_native_prepared_GPU_builder_authorized'] is True
        and manifest['production_admission'] is False and manifest['input_consumption'] is False
        and manifest['coordinator_command'] == owner['cmdline']
        and device == torch.device('cuda', 0) and os.environ.get('QAT_LAB_GPU_LEASE') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', 'Explicit ROOT-owned source0 prepared builder required')
    builder_path = artifact / 'shared_gpu_builder_owned_v1.json'
    require(Path(builder_link['path']) == builder_path and _file_sha(builder_path) == builder_link['sha256'],
        'Exact saved source0 builder receipt path/SHA required')
    builder = json.loads(builder_path.read_text())
    require(builder['pid'] == os.getpid() and builder['start_ticks']
        == int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
        and builder['invocation_id'] == owner['invocation_id']
        and '0::' + builder['control_group'] == Path('/proc/self/cgroup').read_text().strip()
        and builder['cmdline'] == manifest['shared_gpu_builder_command']
        == [part.decode() for part in Path('/proc/self/cmdline').read_bytes().split(b'\0') if part],
        'Actual separate source0 builder PID/start/source/cgroup/argv required')
    req = manifest['resource_request']
    state = json.loads((ROOT / 'grpo_workstation_lab/orchestration/state.json').read_text())
    leases = [row for row in state['active_lab_jobs'] if row.get('id') == manifest['id']]
    require(len(leases) == 1 and leases[0]['unit'] == owner['unit']
        and leases[0]['main_pid_at_launch'] == str(owner['main_pid'])
        and all(leases[0].get(key) == req[key] for key in ('gpu_uuids', 'ports', 'cpu_threads',
            'host_ram_peak_gib_estimate', 'host_ram_reserve_gib', 'docker_slots', 'timeout_seconds')),
        'Actual ROOT-owned shared GPU resource lease required')
    result = subprocess.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'ActiveState', '-p', 'MainPID',
        '-p', 'InvocationID', '-p', 'ControlGroup', '-p', 'MemoryMax', '-p', 'MemorySwapMax',
        '-p', 'CPUQuotaPerSecUSec', '-p', 'RuntimeMaxUSec', '-p', 'TimeoutStopUSec', '-p', 'KillMode', '-p', 'Restart'],
        check=True, capture_output=True, text=True, timeout=8)
    props = dict(row.split('=', 1) for row in result.stdout.splitlines() if '=' in row)
    from qat_bf16_context32k_backward_v5 import duration_us
    require(props['ActiveState'] == 'active' and props['MainPID'] == str(owner['main_pid'])
        and props['InvocationID'] == owner['invocation_id'] and props['ControlGroup'] == owner['control_group']
        and int(props['MemoryMax']) == (req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib']) * 2**30
        and props['MemorySwapMax'] == '0' and duration_us(props['CPUQuotaPerSecUSec']) == req['cpu_threads'] * 1000000
        and duration_us(props['RuntimeMaxUSec']) == req['timeout_seconds'] * 1000000
        and duration_us(props['TimeoutStopUSec']) == req['timeout_stop_seconds'] * 1000000
        and props['KillMode'] == 'control-group' and props['Restart'] == 'no',
        'Actual owned builder systemd resource scope differs')


def build_prepared_creator(backing, plan, device, manifest, owner, admission_link, builder_link):
    """ROOT-only GPU preparation; original native helper once per unique group."""
    _require_gpu_builder(manifest, owner, device, admission_link, builder_link)  # Before any CUDA/NVML action.
    plan = _checked_plan(plan)
    from qat_load_probe import verify_rank_gpu
    gpu = verify_rank_gpu(0)
    require(gpu['uuid'] == manifest['resource_request']['gpu_uuids'][0], 'Actual source0 GPU UUID differs')
    hashes = {}
    native.clear_native_marlin_caches()
    try:
        for key, spec in plan['groups'].items():
            q, scales = native._native_prepared(spec, device)
            for suffix, value in (('q', q), ('scales', scales)):
                cpu = value.cpu().contiguous()
                hashes[key + '::' + suffix] = _copy_creator(backing, plan, key + '::' + suffix, cpu)
                del cpu
            del q, scales
            native.clear_native_marlin_caches()
    finally:
        native.clear_native_marlin_caches()
    return {'phase': 'original240_native_prepared_q_scales_copied', 'tensor_sha256': hashes,
        'owner': owner, 'actual_GPU': gpu, 'production_admission': False,
        'capacity_or_gradient_or_speed_qualified': False}


def _open_owner_fd(entry, owner, size, readonly):
    path = Path(entry['path'])
    require(path.parent == Path('/proc') / str(owner['main_pid']) / 'fd' and path.name.isdecimal(),
        'Only exact live owner borrowed fd paths accepted')
    fd = os.open(path, (os.O_RDONLY if readonly else os.O_RDWR) | os.O_CLOEXEC)
    try:
        stat = os.fstat(fd); seals = fcntl.fcntl(fd, GET_SEALS)
        require((stat.st_dev, stat.st_ino, stat.st_size) == tuple(entry['fstat']) and stat.st_size == size,
            'Exact owner backing fstat/region length required')
        require(seals & REQUIRED_SEALS == REQUIRED_SEALS if readonly else seals & 9 == 0,
            'Allfour reader seals or unsealed writable creator required')
        return fd
    except BaseException:
        os.close(fd); raise


class BorrowedPackedCreator:
    """Separate owned GPU builder writes only the existing unsealed packed fd."""
    def __init__(self, plan, packed_fd_link, owner):
        require_owner(owner)
        self.plan = _checked_plan(plan)
        self._views = []; self._fd = _open_owner_fd(packed_fd_link, owner, self.plan['lengths']['packed'], False)
        try:
            self._map = mmap.mmap(self._fd, self.plan['lengths']['packed'], flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(self._fd); raise

    def creator_view(self, name):
        region, offset, size = self.plan['layout'][name]
        require(region == 'packed', 'Borrowed GPU creator may write only packed q/scales')
        view = memoryview(self._map)[offset:offset + size]
        self._views = [ref for ref in self._views if ref() is not None]; self._views.append(weakref.ref(view))
        return view

    def close(self):
        require(not any(ref() is not None for ref in self._views), 'Release all creator buffers/tensors before packed mapping close')
        self._map.close(); os.close(self._fd)


class ReadonlySharedProvider:
    """Same-unit reader; borrowed owner fd paths, own readonly mappings/views."""
    def __init__(self, plan, fd_links, owner):
        require_owner(owner)
        plan = _checked_plan(plan)
        require(set(fd_links) == {'dense', 'packed'}, 'Exactly two sealed owner fd links required')
        self.plan, self.owner = plan, owner
        self._maps, self._views, self._fds = {}, [], []
        try:
            for region, entry in fd_links.items():
                fd = _open_owner_fd(entry, owner, plan['lengths'][region], True); self._fds.append(fd)
                self._maps[region] = mmap.mmap(fd, plan['lengths'][region], flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        except BaseException:
            self.close(); raise

    def _view(self, name):
        region, offset, size = self.plan['layout'][name]
        view = memoryview(self._maps[region])[offset:offset + size]
        self._views = [ref for ref in self._views if ref() is not None]
        self._views.append(weakref.ref(view))
        return _tensor(view, self.plan['descriptors'][name])

    def dense(self, name, spec):
        require(spec == self.plan['specs'][name], 'Original full dense spec changed')
        return self._view(name)

    def prepared(self, spec):
        key = _group_key(spec)
        original = self.plan['groups'][key]
        require(spec['group_shape'] == original['group_shape'] and spec['path'] == original['path']
            and spec['checkpoint_stat'] == original['checkpoint_stat'], 'Original prepared group identity changed')
        return self._view(key + '::q'), self._view(key + '::scales')

    def close(self):
        require(not any(ref() is not None for ref in self._views), 'Shared tensor/view consumers must be released before backing close')
        for mapping in self._maps.values(): mapping.close()
        for fd in self._fds: os.close(fd)
        self._fds.clear(); self._maps.clear()
