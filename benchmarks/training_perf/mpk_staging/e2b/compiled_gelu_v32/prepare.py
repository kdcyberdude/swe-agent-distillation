"""Prepare mode10 as a patch over immutable stage9; never alter that stage."""
import ast
import difflib
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STAGE = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v9/source')
HEADER = 'include/mirage/persistent_kernel/tasks/ampere/gemma4_elementwise.cuh'
REGISTER = 'src/kernel/task_register.cc'
PYTHON = 'python/mirage/mpk/persistent_kernel.py'
NEW = 'include/mirage/persistent_kernel/tasks/ampere/gemma4_compiled_gelu.cuh'


def sha(raw): return hashlib.sha256(raw).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1: raise ValueError('Pinned original integration site differs: ' + old)
    return source.replace(old, new)


def variants():
    old = {name: (STAGE / name).read_text() for name in (HEADER, REGISTER, PYTHON)}
    h = replace_once(old[HEADER], '#include "tasks/common/common_header.cuh"', '#include "tasks/common/common_header.cuh"\n#include "gemma4_compiled_gelu.cuh"')
    h = replace_once(h, 'MODE<=9', 'MODE<=10')
    h = replace_once(h, '  T const *a=static_cast<T const *>(a_ptr);', '  static_assert(MODE!=10 || ((N==6144 || N==12288) && AUX==0));\n  T const *a=static_cast<T const *>(a_ptr);')
    h = replace_once(h, '      if constexpr(MODE==8)', '      if constexpr(MODE==10) out[i]=T(__fmul_rn(gemma4_compiled_gelu(float(a[i])),float(a[N+i])));\n      if constexpr(MODE==8)')
    c = replace_once(old[REGISTER], 'mode>9', 'mode>10')
    c = replace_once(c, '  int mode=params[0],n=params[1],aux=params[2];', '  int mode=params[0],n=params[1],aux=params[2];\n  if(mode==10 && ((n!=6144 && n!=12288) || aux!=0))\n    throw std::runtime_error("Compiled E2B GELU exact dimensions");')
    c = replace_once(c, '(mode==6?2*n:n)', '((mode==6 || mode==10)?2*n:n)')
    p = replace_once(old[PYTHON], 'mode not in range(10)', 'mode not in range(11)')
    p = replace_once(p, '            expected=2*n if mode==6 else n', '            expected=2*n if mode in (6,10) else n')
    p = replace_once(p, '        binary=mode in (0,1,7,9)', '        if mode==10 and (n not in (6144,12288) or aux!=0):\n            raise ValueError("Compiled E2B GELU exact dimensions")\n        binary=mode in (0,1,7,9)')
    return old, {HEADER: h, REGISTER: c, PYTHON: p, NEW: (HERE / 'gemma4_compiled_gelu.cuh').read_text()}


def bf16(value):
    raw = struct.unpack('<I', struct.pack('<f', value))[0]
    rounded = (raw + 0x7fff + ((raw >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', rounded))[0]


def rounding_counterexample():
    for gate in (-3., -2., -1., -.5, .125, .5, 1., 1.5, 2.):
        for up in (bf16(1.1), bf16(.7), bf16(2.3)):
            g = .5 * gate * (1 + math.tanh(math.sqrt(2 / math.pi) * (gate + .044715 * gate ** 3)))
            staged, fused = bf16(bf16(g) * up), bf16(g * up)
            if staged != fused:
                return dict(represented_BF16_gate=gate, represented_BF16_up=up, staged_result=staged, fused_result=fused,
                    scope='FP64 formula/representation-policy counterexample only, not actual native GPU output')
    raise ValueError('No fixed represented-input counterexample found')


def native_policy():
    # Only the original retained compiler manifest is inventoried; no broad
    # filesystem/model search and no import of emitted GPU wrapper modules.
    cache = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_closed_native_compile_cache_v1')
    manifest = json.loads((cache / 'manifest.json').read_text())
    records = []
    for item in manifest['files']:
        if not item['relative'].endswith('.py'): continue
        path = cache / item['relative']; raw = path.read_bytes()
        if b'def triton_poi_fused_gelu_mul_slice_1(' not in raw: continue
        if sha(raw) != item['sha256']: raise ValueError('Original closed native cache changed')
        tree = ast.parse(raw)
        if not any(isinstance(n, ast.ClassDef) and n.name == 'Runner' for n in tree.body): continue
        embedded = next(n.value.args[1].value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'triton_poi_fused_gelu_mul_slice_1' for t in n.targets))
        function = next(n for n in ast.parse(embedded).body if isinstance(n, ast.FunctionDef) and n.name == 'triton_poi_fused_gelu_mul_slice_1')
        conversions = [ast.unparse(n) for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'to']
        product = next(n.value for n in function.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'tmp17' for t in n.targets))
        if not conversions or any(not x.endswith('.to(tl.float32)') for x in conversions):
            raise ValueError('Selected native emitted GELU dtype policy changed')
        if ast.unparse(product) != 'tmp15 * tmp16': raise ValueError('Original native gated product differs')
        records.append(dict(path=str(path), source_sha256=sha(raw), kernel_source_sha256=sha(embedded.encode()), FP32_conversions=conversions, product=ast.unparse(product)))
    if len(records) != 8: raise ValueError('Eight original compiled wrapper variants required')
    return records


def main():
    out = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/compiled_gelu_candidate_v32')
    out.mkdir(exist_ok=False)
    old, new = variants()
    for name, text in new.items():
        path = out / 'source' / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
    patch = ''.join(''.join(difflib.unified_diff(old.get(n, '').splitlines(True), text.splitlines(True), fromfile='a/' + n if n in old else '/dev/null', tofile='b/' + n)) for n, text in new.items())
    (out / 'mode10.patch').write_text(patch)
    report = dict(prepared=True, GPU_admitted=False, GPU_executed=False, original_stage_modified=False,
        original_sources={name: sha(text.encode()) for name, text in old.items()}, candidate_sources={name: sha(text.encode()) for name, text in new.items()},
        native_policy=native_policy(), counterexample=rounding_counterexample(), mode=10, original_modes_0_to_9_preserved=True,
        required_compiler_policy='No use_fast_math; explicit native polynomial FMA and libdevice tanh. Actual native bits/FP64/performance still require retained real-input GPU checks after successful native335.',
        full_model_norm_RoPE_fusion_qualified=False)
    (out / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    prep = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/compiled_gelu_v32'
    prep.mkdir(parents=True, exist_ok=True)
    (prep / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    (prep / 'mode10.patch').write_text(patch)
    print(json.dumps(dict(prepared=True, GPU_executed=False, native_wrappers=len(report['native_policy']), counterexample=report['counterexample'])))


if __name__ == '__main__': main()
