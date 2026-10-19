"""CPU build and guarded operation-only binding of native Marlin launch families."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
SHAPES = {(2560, 1536), (5120, 1536), (12288, 1536), (24576, 1536),
          (1536, 6144), (1536, 12288)}
RUN_ARGS = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 +
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t])
SYMBOLS = (
    '_ZN6marlin9marlin_mmEPKvS1_PvS2_S2_S2_S2_S2_S2_iiiiS2_RKN4vllm10ScalarTypeES6_S6_S6_bbiiiP11CUstream_stiiibbb',
    '_ZN6marlin17get_marlin_kernelEN4vllm10ScalarTypeES1_S1_S1_iiibbiibi',
    '_ZN6marlin15is_valid_configERKNS_15thread_config_tEiiiiiiibbii',
)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Adapter:
    def __init__(self, library, native_library):
        self.library = ctypes.CDLL(str(library))
        self.error = ctypes.create_string_buffer(4096)
        self.library.launch_init.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
        self.library.launch_init.restype = ctypes.c_int
        self.library.launch_run.argtypes = RUN_ARGS
        self.library.launch_run.restype = ctypes.c_int
        self.library.launch_last_resident_blocks.argtypes = []
        self.library.launch_last_resident_blocks.restype = ctypes.c_int
        if self.library.launch_init(os.fsencode(native_library), self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode())

    def run(self, torch, a, packed, scales, locks, output, temporary, sms, mode):
        m, k = a.shape
        n = output.shape[1]
        assert m in (128, 8192) and (n, k) in SHAPES and output.shape == (m, n)
        assert a.is_cuda and a.device.index == 0 and torch.cuda.current_device() == 0
        assert mode in (0, 1, 2) and sms in (128, 170)
        assert all(t.is_contiguous() and t.device == a.device
                   for t in (a, packed, scales, locks, output, temporary))
        assert a.dtype == output.dtype == scales.dtype == torch.bfloat16
        assert packed.dtype == locks.dtype == torch.int32 and temporary.dtype == torch.float32
        assert packed.shape == (k // 16, n * 2) and scales.shape == (k // 32, n)
        assert locks.numel() >= sms * 4 and temporary.numel() >= sms * 64 * 512
        code = self.library.launch_run(*(t.data_ptr() for t in
            (a, packed, output, temporary, scales, locks)), m, n, k, 0,
            torch.cuda.current_stream(0).cuda_stream, sms, mode, self.error, len(self.error))
        if code:
            raise RuntimeError(self.error.value.decode())
        return output


def compile_adapter(source, header, output):
    import torch
    assert not torch.cuda.is_initialized()
    site = Path(torch.__file__).resolve().parent.parent
    cuda = site / 'nvidia/cu13'
    assert (cuda / 'include/cuda_runtime_api.h').is_file()
    runtime = cuda / 'lib/libcudart.so.13'
    native = site / 'vllm/_C_stable_libtorch.abi3.so'
    output.mkdir(parents=True, exist_ok=True)
    library = output / 'adapter.so'
    assert not library.exists()
    argv = ['c++', '-std=c++20', '-O2', '-shared', '-fPIC',
            '-I' + str(header.parent), '-I' + str(cuda / 'include'),
            '-I' + str(site / 'torch/include'), str(source),
            '-L' + str(runtime.parent), '-Wl,-rpath,' + str(runtime.parent),
            '-Wl,--no-undefined', '-l:libcudart.so.13', '-ldl', '-o', str(library)]
    completed = subprocess.run(argv, text=True, capture_output=True, timeout=90)
    (output / 'compiler_stdout.txt').write_text(completed.stdout)
    (output / 'compiler_stderr.txt').write_text(completed.stderr)
    completed.check_returncode()
    exports = subprocess.check_output(['nm', '-D', '--defined-only', str(native)], text=True)
    assert all(symbol in {line.split()[-1] for line in exports.splitlines()} for symbol in SYMBOLS)
    handle = ctypes.CDLL(str(library))
    handle.launch_run.argtypes = RUN_ARGS
    handle.launch_run.restype = ctypes.c_int
    integer_pointer = ctypes.POINTER(ctypes.c_int)
    handle.launch_partition.argtypes = [ctypes.c_int] * 3 + [integer_pointer] * 3
    handle.launch_partition.restype = ctypes.c_int
    partitions = []
    for m in (128, 8192):
        for n in sorted({shape[0] for shape in SHAPES}):
            for mode in (1, 2):
                remaining, chunks = m, []
                while remaining:
                    rows, m_blocks, blocks = (ctypes.c_int() for _ in range(3))
                    code = handle.launch_partition(remaining, n, mode,
                        ctypes.byref(rows), ctypes.byref(m_blocks), ctypes.byref(blocks))
                    assert code == 0 and 0 < rows.value <= remaining
                    tile = m_blocks.value * 16
                    assert rows.value <= tile or rows.value % tile == 0
                    assert blocks.value == (2 if mode == 2 else 1)
                    chunks.append([rows.value, tile, blocks.value])
                    remaining -= rows.value
                assert sum(chunk[0] for chunk in chunks) == m
                partitions.append(dict(M=m, N=n, mode=mode, chunks=chunks))
    error = ctypes.create_string_buffer(4096)
    code = handle.launch_run(*([None] * 6), 128, 2560, 1536, 0,
                             None, 170, 1, error, len(error))
    assert code == 1 and b'bounded E2B' in error.value
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, CUDA_initialized=False, adapter_sha256=sha(library),
                  source_sha256=sha(source), header_sha256=sha(header),
                  native_library_sha256=sha(native), runtime_sha256=sha(runtime),
                  compiler_command=argv, native_exports_found=list(SYMBOLS),
                  compiled_partition_checks=partitions,
                  compiler_version=subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                  scope='CPU compilation, native export-table, actual compiled row-partition '
                        'coverage/tail checks and null-input rejection only. '
                        'No GPU launch, arithmetic, graph timing or serving qualification.')
    (output / 'build.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CUDA_initialized=False)))


def build(plan, output):
    spec = json.loads(plan.read_text())
    for path, digest in spec['source_sha256'].items():
        assert sha(path) == digest, path
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    argv = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
            '--network=none', '--read-only', '--cpus=1', '--memory=2g', '--memory-swap=2g',
            '--pids-limit=64', '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
            '--tmpfs', '/tmp:rw,size=256m', '-e', 'CUDA_VISIBLE_DEVICES=',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'OMP_NUM_THREADS=1',
            '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
            '--mount', f'type=bind,src={spec["headers"]},dst=/headers,readonly',
            '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/usr/bin/python3',
            IMAGE, '/code/inference_adk_qat_marlin_launch.py', '--compile',
            '--source', '/code/inference_adk_qat_marlin_launch.cpp',
            '--header', '/headers/scalar_type.hpp', '--output', '/work']
    (output / 'launch.json').write_text(json.dumps(dict(command=argv), indent=2) + '\n')
    with (output / 'build.log').open('x') as stream:
        subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=110, check=True)
    result = json.loads((work / 'build.json').read_text())
    assert result['passed'] and not result['CUDA_initialized']
    assert sha(work / 'adapter.so') == result['adapter_sha256']
    (output / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, adapter_sha256=result['adapter_sha256'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--header', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.compile:
        compile_adapter(args.source, args.header, args.output)
    else:
        build(args.plan, args.output)
