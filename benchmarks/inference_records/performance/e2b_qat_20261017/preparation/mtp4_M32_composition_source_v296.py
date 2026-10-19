"""Static feasibility only: preserve native MTP hooks with the qualified M32 policy."""
import ast
import hashlib
import json
from pathlib import Path
import resource

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
SOURCE = ROOT/'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    names = ('inference_adk_qat_mtp_worker.py','inference_adk_qat_prefill_worker.py',
        'inference_adk_qat_local2d.py','inference_adk_qat_prefill_policy.py',
        'inference_adk_qat_prefill_reuse.py')
    trees = {name:ast.parse((SOURCE/name).read_text()) for name in names}
    mtp = next(n for n in trees[names[0]].body if isinstance(n,ast.ClassDef) and n.name=='MtpWorkerExtension')
    prefill = next(n for n in trees[names[1]].body if isinstance(n,ast.ClassDef) and n.name=='PrefillReuseWorkerExtension')
    assert [ast.unparse(n) for n in mtp.bases] == ['Local2DWorkerExtension']
    assert not prefill.bases
    assert {n.name for n in prefill.body if isinstance(n,ast.FunctionDef)} == {
        'local_attention_policy','prefill_attention_policy','set_prefill_attention_policy'}
    assert {n.name for n in mtp.body if isinstance(n,ast.FunctionDef)} == {'mtp_runtime'}
    expected = next(n.value.value for n in trees[names[1]].body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='QUALIFIED_HELPER_SHA' for t in n.targets))
    assert sha(SOURCE/names[4]) == expected
    proofs = []
    for arch in ('sm120','sm89'):
        for kind,version in (('mixed',167),('native',181)):
            path = BASE/f'runs_prefill_{kind}_{arch}_v{version}/closed_audit.json'
            value = json.loads(path.read_text())
            assert value['passed']
            if kind == 'native':
                assert value['matched_cases']==5 and value['actual_M32_calls']>0
                assert all(value['emitted_ID_and_stop_equality'])
            proofs.append(dict(path=str(path),sha256=sha(path),kind=kind,architecture=arch))
    proposed = ('from inference_adk_qat_mtp_worker import MtpWorkerExtension\n'
        'from inference_adk_qat_prefill_worker import PrefillReuseWorkerExtension\n'
        'class MtpPrefillWorkerExtension(PrefillReuseWorkerExtension, MtpWorkerExtension):\n'
        '    pass\n')
    ast.parse(proposed)
    result = dict(static_source_checks_passed=True,runtime_composition_tested=False,
        new_GPU_job_prepared=False,new_GPU_job_enqueued=False,
        source_sha256={str(SOURCE/n):sha(SOURCE/n) for n in names},
        original_M32_helper_sha256=expected,reused_operation_model_proofs=proofs,
        proposed_unexecuted_composition=proposed,
        findings=[
            'Import MTP hooks before the M32 installer. Both use the same pinned original local2D backend source.',
            'The combined class must resolve local_attention_policy through PrefillReuseWorkerExtension because M32 replaces the old local2D callable. Keep mtp_runtime and the original proposer/verifier hooks from MtpWorkerExtension.',
            'Existing M32 dispatch selects only original BF16/global512/8Q/1KV/page16 prefills with max query length>=64. Native short-query/decode and local2D routes remain in that policy.',
            'The earlier non-MTP V183 short screen did not establish a speedup and retained a measured context error. Do not reuse it as MTP4 throughput or joint model evidence.',
        ],
        required_before_any_serving_trial=[
            'Actual CPU import/MRO/forwarding tests of both installers with CUDA uninitialized.',
            'Fresh real MTP4/M32 witnesses on both architectures, with actual selected M32 calls, native proposal/standard verification, correct sharing and unchanged source/precision guards.',
            'Preserve original numerical/quality thresholds and all failed witnesses. Do not promote from static source checks or acceptance counters.',
            'Use the closed valid V291 result and actual measured work mix to decide whether another full ADK screen is warranted.',
        ],scope='Source-only feasibility. No native module import, CUDA initialization, arithmetic execution, MTP4/M32 runtime compatibility, numerical result, task accuracy or MFU gain is established.')
    with (HERE/'mtp4_M32_composition_source_v296.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(static_source_checks_passed=True,helper_SHA_verified=True,
        reused_proofs=len(proofs),runtime_tested=False,GPU_calls=0)))
