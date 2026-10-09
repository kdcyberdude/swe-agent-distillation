"""Default-off launch tuning of the qualified K32/BK16 Neumaier arithmetic."""
import hashlib
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated16 as previous

prior, original = previous.prior, previous.original
HERE, ROOT = original.HERE, original.ROOT
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-compensated-launch-preparation-v1.json'
NAMES = prior.NAMES
CONFIG = dict(block_N=64, block_K=16, chunk_K=32, mode=1, num_stages=2, enable_fp_fusion=False,
              represented_input='BF16', partial='FP32', combination='FP32 Neumaier', output='BF16',
              launches=[[32, 4], [64, 4], [64, 8]], new_launch_variants=2)
POLICY = {**original.POLICY, 'padding': [], 'compensated_launch': CONFIG,
          'retain_shared_F64_references': True, 'F64_reference_archive_cap_bytes': 64 * 2**20}
_COMPILED = {}


def neumaier_mm(a, b, block_m, warps):
    import torch
    original.require([block_m, warps] in CONFIG['launches'] and a.dtype == b.dtype == torch.bfloat16
                     and tuple(a.shape) == (7437, 7437) and tuple(b.shape) == (7437, 512)
                     and not torch.backends.cuda.matmul.allow_tf32
                     and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                     and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, 'Exact qualified represented BF16 arithmetic')
    function = previous.kernel()
    result = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.bfloat16)
    compiled = function[(previous.triton.cdiv(a.shape[0], block_m), previous.triton.cdiv(b.shape[1], CONFIG['block_N']))](
        a, b, result, a.shape[0], b.shape[1], a.shape[1], *a.stride(), *b.stride(),
        block_m, CONFIG['block_N'], CONFIG['block_K'], CONFIG['chunk_K'], CONFIG['mode'],
        num_warps=warps, num_stages=CONFIG['num_stages'], enable_fp_fusion=CONFIG['enable_fp_fusion'])
    _COMPILED[(block_m, warps)] = compiled
    return result


def compiled_metadata():
    # Called after all arithmetic/timing; binary inspection is outside GPU event intervals.
    records = {}
    for (block_m, warps), kernel in _COMPILED.items():
        ptx, cubin = kernel.asm['ptx'], kernel.asm['cubin']
        original.require(isinstance(ptx, str) and isinstance(cubin, bytes)
                         and kernel.n_regs >= 0 and kernel.n_spills >= 0 and kernel.metadata.shared >= 0,
                         'Actually launched compiled kernel resource metadata')
        records[str(block_m) + 'x64-w' + str(warps)] = dict(n_regs=kernel.n_regs, n_spills=kernel.n_spills,
            shared_bytes=kernel.metadata.shared, compiler_hash=kernel.hash,
            PTX_sha256=hashlib.sha256(ptx.encode()).hexdigest(), cubin_sha256=hashlib.sha256(cubin).hexdigest(),
            PTX_bytes=len(ptx.encode()), cubin_bytes=len(cubin), target_arch=kernel.metadata.target.arch,
            num_warps=kernel.metadata.num_warps, source_path=str(Path(previous.__file__)), source_sha256=original.sha(previous.__file__))
    return records


def source():
    code = previous.source()
    before = "            candidates = (('BF16_chunk16_FP32_Kahan', lambda: compensated_mm(a, b, 16, 0)),\n" \
             "                          ('BF16_chunk32_FP32_Neumaier', lambda: compensated_mm(a, b, 32, 1)))\n"
    after = "            candidates = (('Neumaier_32x64_w4_control', lambda: neumaier_mm(a, b, 32, 4)),\n" \
            "                          ('Neumaier_64x64_w4', lambda: neumaier_mm(a, b, 64, 4)),\n" \
            "                          ('Neumaier_64x64_w8', lambda: neumaier_mm(a, b, 64, 8)))\n"
    patches = [(before, after),
        ('e2b_attention_bmm_alignment_compensated16_operation_v1', 'e2b_attention_bmm_alignment_compensated_launch_operation_v1'),
        ('            reference_cpu = reference.cpu().numpy()\n',
         '            reference_cpu = reference.cpu().numpy()\n'
         '            import numpy as np\n'
         '            reference_path = output / (case["name"] + "-represented-F64-reference.npy")\n'
         '            with reference_path.open("xb") as stream:\n                np.save(stream, reference_cpu, allow_pickle=False)\n'
         '            require(sum(p.stat().st_size for p in output.glob("*-represented-F64-reference.npy")) <= POLICY["F64_reference_archive_cap_bytes"], "Bounded reusable F64 references")\n'
         '            reference_artifact = dict(path=str(reference_path), sha256=sha(reference_path), dtype="float64",\n'
         '                shape=list(reference_cpu.shape), actual_fixture=case["proof"], represented_A_sha256=case["tensors"]["A"]["payload_sha256"],\n'
         '                represented_B_sha256=case["tensors"]["B"]["payload_sha256"], Torch_git=torch.version.git_version)\n'),
        ("                timing=timings, numerical=numerical, screen=screened,\n",
         "                timing=timings, numerical=numerical, screen=screened, retained_F64_reference=reference_artifact,\n"),
        ("        write(output / 'operation-result.json', dict(",
         "        write(output / 'compiled-kernel-metadata.json', compiled_metadata())\n        write(output / 'operation-result.json', dict("),
    ]
    for before, after in patches:
        original.require(code.count(before) == 1, 'Frozen launch-only operation seam changed')
        code = code.replace(before, after, 1)
    return code


def run(plan, output):
    def cases(binding):
        rows = original.capture_cases(binding)
        return [row for name in NAMES for row in rows if row['name'] == name]

    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'NAMES': NAMES, 'POLICY': POLICY, 'capture_cases': cases,
                 'plan_contract': previous.previous.previous.plan_contract, 'guard_owned_modules': prior.guard_owned_modules,
                 'neumaier_mm': neumaier_mm, 'compiled_metadata': compiled_metadata, 'CONFIG': CONFIG}
    exec(compile(source(), __file__ + ':same-arithmetic-two-launch-variants-retained-reference', 'exec'), namespace)
    return namespace['run'](plan, output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output, 'Exact root plan and fresh output required')
        run(args.plan, args.output)
