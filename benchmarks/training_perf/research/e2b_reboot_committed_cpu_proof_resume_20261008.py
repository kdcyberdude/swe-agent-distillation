"""Focused reboot-epoch/source/interface checks; no actual cycle outcomes."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(output):
    began = time.monotonic()
    import e2b_reboot_committed_admission_resume_20261008 as admission
    import e2b_offpolicy_parent_reboot_committed_resume_20261008 as entry
    import e2b_grpo_reboot_committed_readout_resume_20261008 as reader
    checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)
    def rejects(name, function):
        try: function()
        except (ValueError, KeyError, AssertionError): checks.append(name); return
        raise AssertionError('Accepted ' + name)
    old = json.loads((HERE / 'e2b-grpo-committed-resume-20261008-packet-v1.json').read_text())
    packet = copy.deepcopy(old)
    probe = json.loads(admission.PROBE.read_text())
    current = {**old['graphics_session'], 'boot_id': probe['boot_id']}
    packet['graphics_session'] = current
    packet['graphics_epoch_rebinding']['root_compute_probe'] = {'path': str(admission.PROBE), 'sha256': admission.PROBE_SHA}
    packet['graphics_epoch_rebinding']['previous_root_probe'] = probe['previous_probe']
    packet['source_sha256'][str(admission.PROBE)] = admission.PROBE_SHA
    proof = {'qualified_graphics_session': old['graphics_epoch_rebinding']['previous_qualified_identity']}
    expected = {key: current[key] for key in ('pid', 'start_ticks', 'UID', 'boot_id', 'argv_sha256', 'cwd', 'exe')}
    with patch.object(admission, 'process_identity', return_value=expected):
        check('source_bound_current_boot_accepted_without_reusing_historical_boot_identity', admission.graphics_epoch_gate(packet, proof))
        for key, value in [('boot_id', old['graphics_session']['boot_id']), ('pid', 9999), ('start_ticks', 1),
                ('UID', 1), ('argv_sha256', 'f' * 64), ('allowed_training_graphics_gpus', [0, 2])]:
            bad = copy.deepcopy(packet); bad['graphics_session'][key] = value
            rejects('packet_' + key + '_mismatch_rejected', lambda bad=bad: admission.graphics_epoch_gate(bad, proof))
        bad = copy.deepcopy(packet); bad['graphics_epoch_rebinding']['previous_qualified_identity']['boot_id'] = current['boot_id']
        rejects('historical_qualified_boot_cannot_be_overwritten', lambda: admission.graphics_epoch_gate(bad, proof))
        bad = copy.deepcopy(packet); bad['graphics_epoch_rebinding']['previous_root_probe']['sha256'] = 'f' * 64
        rejects('previous_root_probe_lineage_cannot_change', lambda: admission.graphics_epoch_gate(bad, proof))
        bad = copy.deepcopy(packet); bad['graphics_epoch_rebinding']['root_compute_probe']['sha256'] = 'f' * 64
        rejects('current_probe_hash_cannot_change', lambda: admission.graphics_epoch_gate(bad, proof))
    for key, value in [('boot_id', old['graphics_session']['boot_id']), ('start_ticks', 1)]:
        with patch.object(admission, 'process_identity', return_value={**expected, key: value}):
            rejects('actual_live_' + key + '_mismatch_rejected', lambda: admission.graphics_epoch_gate(packet, proof))
    # Independently exercise each new probe schema guard with a tiny re-pinned
    # synthetic probe. Real root probe/source pins are never edited.
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / 'probe.json'
        for name, mutate in [
            ('before_after_identity', lambda p: p['exact_process_before_after']['after'].update(start_ticks=1)),
            ('current_boot_in_probe', lambda p: p.update(boot_id=old['graphics_session']['boot_id'])),
            ('query_scope', lambda p: p.update(compute_command=['foreign-query'])),
            ('previous_probe', lambda p: p['previous_probe'].update(sha256='f' * 64)),
            ('schema', lambda p: p.update(schema='old_without_boot')),
            ('sole_compute_scope', lambda p: p.update(compute_GPU0_or_GPU2=True))]:
            bad_probe = copy.deepcopy(probe); mutate(bad_probe)
            raw = json.dumps(bad_probe).encode(); path.write_bytes(raw); digest = hashlib.sha256(raw).hexdigest()
            bad_packet = copy.deepcopy(packet)
            bad_packet['graphics_epoch_rebinding']['root_compute_probe'] = {'path': str(path), 'sha256': digest}
            bad_packet['source_sha256'][str(path)] = digest
            with patch.object(admission, 'PROBE', path), patch.object(admission, 'PROBE_SHA', digest), \
                 patch.object(admission, 'process_identity', return_value=expected):
                rejects('probe_' + name + '_guard_rejected', lambda: admission.graphics_epoch_gate(bad_packet, proof))
    old_observer = HERE / 'e2b_committed_sampler_resume_20261008.py'
    new_observer = HERE / 'e2b_reboot_committed_sampler_resume_20261008.py'
    check('committed_observer_implementation_bytes_unchanged', old_observer.read_bytes() == new_observer.read_bytes())
    code, before, after = admission.source()
    check('original_model_q_task_preflight_all_bytes_unchanged_after_one_graphics_seam_inverse',
          code.replace(after, before) == admission.SOURCE.read_text())
    old_tree = ast.parse((HERE / 'e2b_grpo_committed_readout_resume_20261008.py').read_text())
    new_tree = ast.parse(Path(reader.__file__).read_text())
    for name in ('committed', 'read', 'pin', 'admission', 'roles', 'assess', 'main'):
        a = next(node for node in old_tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        b = next(node for node in new_tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        check('independent_' + name + '_AST_unchanged', ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False))
    runtime = entry.prepared()
    check('fresh_learner_admission_CLI_binding', runtime.main.__globals__['LEARNER'] == entry.LEARNER)
    check('parent_collector_new_self_binding', Path(runtime.main.__globals__['__file__']) == Path(entry.__file__))
    check('session_CPU_guard_retained', runtime.Parent.gate.__globals__['_resume_bind_roles'].__name__ == 'bind_roles')
    quiet = subprocess.run([sys.executable, reader.__file__], check=True, capture_output=True, text=True, timeout=5)
    check('prospective_CPU_reader_defaultoff_no_outcome_reads', json.loads(quiet.stdout)['status'] == 'prepared_only')
    check('no_framework_model_GPU_imports', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers')))
    report = {'schema': 'e2b_reboot_committed_CPU_source_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0,
        'new_actual_outcome_reads': 0, 'root_probe': {'path': str(admission.PROBE), 'sha256': admission.PROBE_SHA},
        'source_sha256': {str(HERE / name): hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in
            ('e2b_reboot_committed_sampler_resume_20261008.py', 'e2b_reboot_committed_admission_resume_20261008.py',
             'e2b_reboot_committed_learner_resume_20261008.py', 'e2b_offpolicy_parent_reboot_committed_resume_20261008.py',
             'e2b_grpo_reboot_committed_readout_resume_20261008.py', Path(__file__).name)},
        'scope': 'Focused current/historical boot/probe/identity source guards. Observer byte-identical; unchanged raw-row, original objective/terminal and session CPU guards reuse prior successful proofs. Private preflight graphics seam inverse exact. No model/HTTP/container/native sampler/numerical or training assessment.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'source_proof_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                      'wall_seconds': report['wall_seconds']}))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    main(Path(sys.argv[1]))
