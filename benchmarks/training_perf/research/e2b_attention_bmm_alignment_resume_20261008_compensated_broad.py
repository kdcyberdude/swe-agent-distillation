"""Default-off hybrid AV/dQ screen on every prespecified actual captured head."""
import ast
import copy
import hashlib
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_capture_allheads_v3 as capture
import e2b_attention_bmm_alignment_resume_20261008_compensated as kahan
import e2b_attention_bmm_alignment_resume_20261008_compensated16 as neumaier

original = kahan.original
HERE, ROOT, UUID = original.HERE, original.ROOT, original.UUID
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-compensated-broad-preparation-v1.json'
NAMES = ('forward-AV', 'backward-QK-1')
CONFIG = {
    'forward-AV': dict(block_M=32, block_N=64, block_K=32, chunk_K=128, num_warps=4,
                       num_stages=2, enable_fp_fusion=False, combination='FP32 Kahan'),
    'backward-QK-1': dict(block_M=64, block_N=64, block_K=16, chunk_K=32, mode=1,
                          num_warps=4, num_stages=2, enable_fp_fusion=False, combination='FP32 Neumaier'),
}
POLICY = {**original.POLICY, 'padding': [], 'hybrid': CONFIG,
          'retain_shared_F64_references': True, 'F64_reference_archive_cap_bytes': 576 * 2**20,
          'maximum_new_GPU_F64_contractions': 18, 'CPU_F64_contractions': 0}
_COMPILED = {}
_REFERENCE_COUNT = 0


def plan_contract(prep, plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan) - set(prep) == {'root_source_admission', 'capture_audits'}, 'Actual root admission and two typed captures required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            original.require(plan[key] == value, 'Protected broader contract changed: ' + key)
    original.require(all(plan['source_sha256'].get(p) == h for p, h in prep['source_sha256'].items()), 'Prepared source omitted')
    original.require(set(plan['capture_audits']) == {'1', '5'}, 'Both prespecified actual captures required')
    for link in [plan['root_source_admission'], *plan['capture_audits'].values()]:
        original.require(set(link) == {'path', 'sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'], 'Pinned actual audit/admission')


def capture_cases(plan):
    cases = []
    for rank in (1, 5):
        binding = plan['capture_bindings'][str(rank)]
        link = plan['capture_audits'][str(rank)]
        original.require(link['path'] == binding['audit_path'] and original.sha(link['path']) == link['sha256'], 'Exact typed audit path/SHA')
        audit = original.read(link['path'])
        job = Path(binding['job'])
        n, heads = capture.CASES[rank]
        original.require(audit['schema'] == 'e2b_attention_actual_head_capture_readout_v3'
            and audit['status'] == 'ACTUAL_SELECTED_GLOBAL_AV_DQ_HEADS_RETAINED' and audit['capture_verified'] is True
            and audit['actual_owned_import_closure_complete'] is True and audit['actual_fixture_rank'] == rank
            and audit['represented_heads'] == heads and audit['input_tokens'] == n and audit['actual_payloads'] == 3
            and audit['incoming_QK_is_native_dQ_A'] is True and audit['GPU_receipt']['label'] == job.name
            and audit['GPU_receipt']['exit_code'] == 0 and not audit['GPU_receipt'].get('resource_violation')
            and audit['capture_result_sha256'] == original.sha(job / 'worker/capture-result.json'), 'Successful actual source-bound capture')
        original.require(original.read(job / 'receipt.json') == audit['GPU_receipt']
            and plan['source_sha256'].get(str(job / 'worker/capture-result.json')) == audit['capture_result_sha256'], 'Pinned actual receipt/result unchanged')
        original.require(original.sha(binding['plan']['path']) == binding['plan']['sha256']
            and original.sha(binding['manifest']['path']) == binding['manifest']['sha256']
            and original.read(job / 'job.json') == original.read(binding['manifest']['path'])
            and original.read(job / 'worker/executed-plan.json') == original.read(binding['plan']['path']), 'Exact admitted capture execution')
        rows = {row['name']: row for row in audit['operations']}
        original.require(set(rows) == set(NAMES) and len(audit['operations']) == 2, 'Both retained native operations required')
        for name in NAMES:
            row = rows[name]
            path = job / 'worker' / (name + '.safetensors')
            original.require(row['proof'] == dict(path=str(path), sha256=original.sha(path))
                and plan['source_sha256'].get(str(path)) == row['proof']['sha256']
                and row['original_operator'] == 'aten.bmm.default' and row['source_attention_layer'] == 4
                and row['original_result_returned'] is True and set(row['tensors']) == {'A', 'B', 'Y'}, 'Actual native fixture/source identity')
            for key, shape, stride in (('A', [8,n,n], [n*n,n,1]), ('B', [8,n,512], [0,512,1]), ('Y', [8,n,512], [n*512,512,1])):
                meta = row['tensors'][key]
                representation = 'actual_head0' if rank == 5 else ('native_zero_head_stride' if key == 'B' else 'all_actual_heads')
                represented_shape = shape[1:] if representation != 'all_actual_heads' else shape
                original.require(meta['shape'] == shape and meta['stride'] == stride and meta['dtype'] == 'torch.bfloat16'
                    and meta['device'] == 'cuda:0' and meta['finite_checked'] is True and meta['represented_heads'] == heads
                    and meta['representation'] == representation and meta['represented_shape'] == represented_shape, 'Actual original geometry/head/stride representation')
            for head in heads:
                cases.append({**copy.deepcopy(row), 'rank': rank, 'head': head, 'input_tokens': n,
                              'case_id': 'rank' + str(rank) + '-head' + str(head) + '-' + name})
    original.require([(r['rank'],r['head'],r['name']) for r in cases] == [
        (rank,head,name) for rank in (1,5) for name in NAMES for head in capture.CASES[rank][1]], 'No actual heads omitted or substituted')
    return cases


def load_actual_head(case):
    from safetensors import safe_open
    stored = {}
    with safe_open(case['proof']['path'], framework='pt', device='cpu') as archive:
        for key in ('A', 'B', 'Y'):
            meta = case['tensors'][key]
            value = archive.get_slice(key)
            original.require(value.get_shape() == meta['represented_shape'], 'Exact retained shape')
            # A zero native head stride is an original alias, retained once, not a generated head.
            stored[key] = value[case['head']] if meta['representation'] == 'all_actual_heads' else value[:]
    return stored


def hybrid_mm(a, b, name):
    import torch
    original.require(name in NAMES and a.dtype == b.dtype == torch.bfloat16 and a.is_cuda and b.is_cuda
        and a.shape[0] == a.shape[1] in (7437,8126) and tuple(b.shape) == (a.shape[1],512)
        and tuple(a.stride()) == (a.shape[1],1) and tuple(b.stride()) == (512,1)
        and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, 'Exact actual BF16 AV/dQ contract')
    module = kahan if name == 'forward-AV' else neumaier
    function, config = module.kernel(), CONFIG[name]
    result = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.bfloat16)
    extra = [config['mode']] if name == 'backward-QK-1' else []
    compiled = function[(module.triton.cdiv(a.shape[0],config['block_M']),module.triton.cdiv(b.shape[1],config['block_N']))](
        a,b,result,a.shape[0],b.shape[1],a.shape[1],*a.stride(),*b.stride(),
        config['block_M'],config['block_N'],config['block_K'],config['chunk_K'],*extra,
        num_warps=config['num_warps'],num_stages=config['num_stages'],enable_fp_fusion=config['enable_fp_fusion'])
    _COMPILED[(name,a.shape[0])] = (compiled,module)
    return result


def represented_hash(value, torch):
    return hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B')).hexdigest()


def reference_count():
    return _REFERENCE_COUNT


def reference_for_case(torch, case, stored, a, b, output, plan):
    import numpy as np
    global _REFERENCE_COUNT
    a_sha, b_sha = [represented_hash(stored[key],torch) for key in ('A','B')]
    cache = plan['reusable_head0_references'].get(case['name']) if (case['rank'],case['head']) == (1,0) else None
    reuse = bool(cache and a_sha == cache['represented_A_sha256'] and b_sha == cache['represented_B_sha256']
                 and cache['shape'] == [case['input_tokens'],512] and cache['Torch_git'] == torch.version.git_version)
    if reuse:
        original.require(original.sha(cache['path']) == cache['sha256'], 'Qualified reference artifact remains exact')
        reference_cpu = np.load(cache['path'],allow_pickle=False)
        original.require(reference_cpu.dtype == np.float64 and list(reference_cpu.shape) == cache['shape']
                         and np.isfinite(reference_cpu).all(), 'Exact reused represented F64 array')
    else:
        _REFERENCE_COUNT += 1
        original.require(_REFERENCE_COUNT <= POLICY['maximum_new_GPU_F64_contractions'], 'Fixed GPU F64 reference count')
        reference = torch.mm(a.double(),b.double())
        original.require(reference.dtype == torch.float64 and bool(torch.isfinite(reference).all()), 'Same represented BF16 F64 contraction')
        reference_cpu = reference.cpu().numpy()
        del reference
    path = output / (case['case_id'] + '-represented-F64-reference.npy')
    with path.open('xb') as stream:
        np.save(stream,reference_cpu,allow_pickle=False)
    original.require(sum(p.stat().st_size for p in output.glob('*-represented-F64-reference.npy')) <= POLICY['F64_reference_archive_cap_bytes'], 'Bounded retained references')
    binding = dict(path=str(path),sha256=original.sha(path),dtype='float64',shape=list(reference_cpu.shape),
        actual_fixture=case['proof'],actual_fixture_rank=case['rank'],actual_head=case['head'],
        represented_A_sha256=a_sha,represented_B_sha256=b_sha,Torch_git=torch.version.git_version,
        reused_prior_reference=cache if reuse else None,new_GPU_F64_contraction=not reuse,CPU_F64_contractions=0)
    return reference_cpu,binding


def compiled_metadata(output):
    records = {}
    for (name,n),(kernel,module) in _COMPILED.items():
        stem = name + '-N' + str(n)
        ptx,cubin = kernel.asm['ptx'].encode(),kernel.asm['cubin']
        original.require(isinstance(cubin,bytes) and kernel.n_regs >= 0 and kernel.n_spills >= 0 and kernel.metadata.shared >= 0, 'Actual launched compiled resources')
        links = {}
        for kind,data in (('ptx',ptx),('cubin',cubin)):
            path = output / (stem + '.' + kind)
            with path.open('xb') as stream:
                stream.write(data)
            links[kind] = dict(path=str(path),sha256=original.sha(path),bytes=len(data))
        records[stem] = dict(n_regs=kernel.n_regs,n_spills=kernel.n_spills,shared_bytes=kernel.metadata.shared,
            compiler_hash=kernel.hash,target_arch=kernel.metadata.target.arch,num_warps=kernel.metadata.num_warps,
            source_path=str(Path(module.__file__)),source_sha256=original.sha(module.__file__),artifacts=links)
    original.require(sum(link['bytes'] for row in records.values() for link in row['artifacts'].values()) <= 16 * 2**20, 'Four bounded compiled artifact pairs')
    return records


def original_run_source():
    raw = Path(original.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name == 'run')
    return ast.get_source_segment(raw,node)


def patches():
    raw = original_run_source()
    start,stop = raw.index('            def native_bmm_onehead():'),raw.index('            def timing(function):')
    return [
        ("TimeoutError('BMM operation120s')", "TimeoutError('Broader operation240s')"),
        ('signal.setitimer(signal.ITIMER_REAL, 120)','signal.setitimer(signal.ITIMER_REAL, 240)'),
        ("time.monotonic() - began <= 120, 'Whole operation cost cap exceeded'", "time.monotonic() - began <= 240, 'Whole operation cost cap exceeded'"),
        ('    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n',
         '    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n'
         '    import e2b_gelu_product_backward_readout_resume_20261008\n    import sft31_sdpa_fp64_reference_v1\n'
         '    import sft31_attention_tail_audit_v1\n    owned_modules = guard_owned_modules(plan)\n'
         '    write(output / "owned-module-inventory-before-arithmetic.json", owned_modules)\n'),
        ("            stored = load_file(case['proof']['path'], device='cpu')\n",'            stored = load_actual_head(case)\n'),
        ("list(stored[key].shape) == meta['represented_shape']", "list(stored[key].shape) == meta['shape'][1:]"),
        ("'Original head0 operand strides required'", "'Original actual per-head operand strides required'"),
        (raw[start:stop],'            # Original padding and one-head BMM arms replaced by the fixed hybrid.\n\n'),
        ("            require(padding_shape(a.shape, b.shape, 8) == padding_shape(a.shape, b.shape, 16),\n"
         "                    'The observed 7437 extents give identical alignment8/16 shapes')\n",
         '            # Geometry was checked against actual native capture metadata.\n'),
        ("            candidates = (('native_bmm_onehead', native_bmm_onehead), ('padding8_mm', lambda: padded(8)))\n",
         "            candidates = (('hybrid_' + case['name'], lambda: hybrid_mm(a,b,case['name'])),)\n"),
        ("            screened['padding16_mm'] = dict(status='IDENTICAL_SHAPE_AND_ARITHMETIC_ALIAS', measured_arm='padding8_mm',\n"
         "                                            identical_padded_shapes=padding_shape(a.shape, b.shape, 16))\n",
         '            # Every selected head receives its own screen; no padding alias.\n'),
        ('            reference = torch.mm(a.double(), b.double())\n'
         "            require(reference.dtype == torch.float64 and bool(torch.isfinite(reference).all()), 'Fresh represented F64 contraction')\n"
         '            reference_cpu = reference.cpu().numpy()\n            del reference\n',
         '            reference_cpu,reference_artifact = reference_for_case(torch,case,stored,a,b,output,plan)\n'),
        ("numerical = {'captured_bmm_head0':", "numerical = {'captured_bmm_actual_head':"),
        ("results.append(dict(name=case['name'], original_capture=case['proof'], actual_head=0,",
         "results.append(dict(name=case['name'], case_id=case['case_id'], actual_fixture_rank=case['rank'], original_capture=case['proof'], actual_head=case['head'],"),
        ("reference='Fresh F64 torch.mm on identical represented BF16 A/B; reused for every arm of this contraction',",
         "reference='Shared F64 on identical actual represented BF16 A/B; exact hash-matched prior reuse or new GPU contraction',"),
        ('timing=timings, numerical=numerical, screen=screened,','timing=timings, numerical=numerical, screen=screened, retained_F64_reference=reference_artifact,'),
        ("        write(output / 'operation-result.json', dict(schema='e2b_attention_bmm_alignment_operation_v1',",
         "        write(output / 'compiled-kernel-metadata.json', compiled_metadata(output))\n"
         "        write(output / 'operation-result.json', dict(schema='e2b_attention_bmm_alignment_broad_hybrid_operation_v1',"),
        ('            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n',
         '            owned_modules_before_arithmetic=owned_modules, owned_modules_at_exit=guard_owned_modules(plan),\n'
         '            precision_flags_false_during_arithmetic_source_guarded=True, compensated_launch_configuration=CONFIG,\n'
         '            new_GPU_F64_contractions=reference_count(), CPU_F64_contractions=0,\n'
         '            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n'),
    ]


def source():
    code = original_run_source()
    for before,after in patches():
        original.require(code.count(before) == 1 and after not in code,'Exact original broader operation seam')
        code = code.replace(before,after,1)
    return code


def inverse(code):
    for before,after in reversed(patches()):
        original.require(code.count(after) == 1,'Exact broader operation inverse seam')
        code = code.replace(after,before,1)
    return code


def run(plan,output):
    namespace = {**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'POLICY':POLICY,
        'CONFIG':CONFIG,'capture_cases':capture_cases,'plan_contract':plan_contract,'load_actual_head':load_actual_head,
        'guard_owned_modules':capture.guard_owned_modules,'hybrid_mm':hybrid_mm,
        'reference_for_case':reference_for_case,'compiled_metadata':compiled_metadata,'reference_count':reference_count}
    exec(compile(source(),__file__ + ':original-envelope-all-actual-heads-two-geometries','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact root plan and fresh output required')
        run(args.plan,args.output)
