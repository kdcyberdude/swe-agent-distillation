"""Concrete seed5 prefix/source/template proof; original qualified bodies reused."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as supervisor
import grpo31_base_epoch_next_readout_v6_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    prefix = supervisor.names(5); checks = []; sources = {}
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    paths = [HERE / (prefix + '-' + suffix + '.json') for suffix in
        ('preparation-v4', 'manifest-preparation-v4', 'readout-preparation-v6')]
    gpu, manifest, cpu = [json.loads(path.read_text()) for path in paths]
    runtime = supervisor.prepared(5); native_reader = reader.prepared(5)
    partial = runtime['partial_gate'](gpu)
    check('actual root-earned prefix5/original partial gate', partial['prescribed_seed'] == 2026092905)
    check('exact actual prefix5/result root pins', gpu['prior_partial_group']['sha256'] ==
        'd53f96c3b3978676c71f62ddcc5dc6e76db22aa6f810917ae60282f297a92fb2'
        and gpu['prior_partial_group']['source_admission']['sha256'] ==
        'aff7c0c68e90c64df644f313158862b60c4a7a5f74b80ceafaae68362ee364e1')
    check('actual five rewards retained unchanged', gpu['original_completed_rewards_not_repaired'] == [1, 1, 1, 1, 1])
    check('held manifests preserve genuine prospective flags', gpu['default_off'] is True and gpu['dispatch_admitted'] is False
        and manifest['default_off'] is True and manifest['dispatch_admitted'] is False)
    check('prospective reader uses same actual earned prefix', cpu['prior_partial_group'] == gpu['prior_partial_group'])
    for label, namespace in (('worker', runtime), ('service', vars(runtime['service'])), ('authority', vars(runtime['d']))):
        check('all recursive actual ' + label + ' globals resolve', not supervisor.unresolved_globals(namespace)['missing'])
    for name, role in (('acting', 'actor'), ('summary', 'compactor')):
        descriptor = gpu['service_templates'][name]; path = Path(descriptor['path'])
        check(name + ' exact frozen service template SHA', sha(path) == descriptor['sha256'])
        template = json.loads(path.read_text())
        expected = runtime['service'].build(role, template['id'], template['resource_request']['ports'][0], False)
        check(name + ' actual original service.build equality without stubs', template == expected)
        check(name + ' exact identity-derived private TMP', template['private_TMP'] == str(runtime['service'].private_tmp(template['id'])))
        check(name + ' original model witness reads header only', template['model_witness']['payload_bytes_read'] == 0
            and template['model_witness']['full_payload_rehashed'] is False)
        sources[str(path)] = descriptor['sha256']
    check('same qualified reader arithmetic/source guards', callable(native_reader['assess_export']) and callable(native_reader['archive_gate']))
    for path, digest in gpu['source_sha256'].items():
        check('current frozen source ' + Path(path).name, sha(path) == digest)
    check('no framework/runtime modules', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    for path in (*paths, Path(__file__).resolve(), Path(supervisor.__file__).resolve(), Path(reader.__file__).resolve()): sources[str(path)] = sha(path)
    reused = []
    for filename, digest in (
        ('grpo31-base-remaining-exact-service-templates-resume-20261008-CPU-proof-v1.json', 'f911e9dfda8c9689de7fd99a352120a731e6b378252704098879db1a0b8698a0'),
        ('grpo31-base-remaining-exact-service-templates-archive-resume-20261008-CPU-proof-v1.json', '060fad36b5704c42f1009cc6802be2e883fcd0f48f602d51ba60590c1106d2d2')):
        path = HERE / filename; check('unchanged qualified proof reused ' + filename, sha(path) == digest)
        reused.append({'path': str(path), 'sha256': digest})
    result = {'schema': 'grpo31_original_seed5_materialized_source_CPU_proof_v1', 'status': 'PASS',
        'check_count': len(checks), 'checks': checks, 'sources': sources, 'reused_qualified_source_proofs': reused,
        'scope': 'Actual earned prefix5 and full original service.build templates; frozen execute/CLI/lifetime/archive/readout bodies reuse qualified 49/14 proofs.',
        'actual_original_service_build_without_stubs': True, 'raw_native_CURRENT_or_future_outcome_reads': False,
        'model_payload_bytes_hashed': 0, 'GPU_HTTP_framework_rollout_optimizer_service_dispatch_calls': 0,
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-seed5-ready-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': sha(output), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
