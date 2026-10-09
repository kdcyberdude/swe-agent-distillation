"""Tiny independent archived current-boot readout addendum; no new outcomes."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import e2b_grpo_reboot_committed_readout_resume_20261008 as reader


def main():
    began = time.monotonic()
    checks = []
    def rejects(label, function):
        try: function()
        except (ValueError, KeyError): checks.append(label); return
        raise AssertionError('Accepted ' + label)
    packet_path = reader.HERE / 'e2b-grpo-reboot-committed-resume-20261008-packet-v1.json'
    assert reader.sha(packet_path) == 'c74546bf2a4f2be574a52dfa2ba728a5bd760e84a436594b77872e7641333670'
    packet = reader.read(packet_path)
    source_proof = reader.HERE / 'e2b-grpo-reboot-committed-resume-20261008-CPU-proof-v1.json'
    assert reader.sha(source_proof) == 'ee8b5ab7c2aa38951bd839eb0e10002572ac1bb48e3941554fbf091bc12885ca'
    previous_proof = reader.HERE / 'e2b-grpo-committed-readout-resume-20261008-CPU-proof-v1.json'
    assert reader.sha(previous_proof) == 'baae91b0caf50ee2d8f5434a5d0320f42e502b487f1741af8947b42001cf1340'
    assert reader.read(source_proof)['source_sha256'][str(Path(reader.__file__))] == reader.sha(reader.__file__)
    checks.append('focused32-source-proof_and_original28-readout-proof_pins_reused_unchanged')
    with tempfile.TemporaryDirectory() as temporary:
        job = Path(temporary); (job / 'sources').mkdir()
        raw = reader.PROBE.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == reader.PROBE_SHA
        (job / 'sources' / reader.PROBE_SHA).write_bytes(raw)
        reader.committed_packet(job, packet)
        checks.append('prospective_real_root_probe_current_boot_and_unchanged_historical_epoch_pass')
        for key, value in [('boot_id', packet['graphics_epoch_rebinding']['previous_qualified_identity']['boot_id']),
                           ('start_ticks', 1), ('allowed_training_graphics_gpus', [0, 2])]:
            bad = copy.deepcopy(packet); bad['graphics_session'][key] = value
            rejects('readout_packet_' + key + '_rejects', lambda: reader.committed_packet(job, bad))
        bad = copy.deepcopy(packet)
        bad['graphics_epoch_rebinding']['previous_root_probe']['sha256'] = 'f' * 64
        rejects('readout_archived_previous_probe_lineage_rejects', lambda: reader.committed_packet(job, bad))
        bad_probe = json.loads(raw); bad_probe['exact_process_before_after']['after']['boot_id'] = 'foreign'
        (job / 'sources' / reader.PROBE_SHA).write_text(json.dumps(bad_probe))
        rejects('readout_changed_current_boot_process_envelope_rejects', lambda: reader.committed_packet(job, packet))
    assert not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers'))
    checks.append('stdlib_only_known_root_metadata_no_candidate_cycle_outcomes')
    prep = reader.HERE / 'e2b-grpo-reboot-committed-readout-resume-20261008-preparation-v1.json'
    report = {'schema': 'e2b_GRPO_reboot_committed_readout_CPU_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks), 'reader_sha256': reader.sha(reader.__file__),
        'proof_source_sha256': reader.sha(__file__), 'preparation_sha256': reader.sha(prep),
        'reused_source_proof': {'path': str(source_proof), 'sha256': reader.sha(source_proof)},
        'reused_original_readout_proof': {'path': str(previous_proof), 'sha256': reader.sha(previous_proof)},
        'seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0,
        'new_actual_outcome_reads': 0,
        'scope': 'New independent archived probe/boot checks only; unchanged raw-row/objective/episode/energy/session source checks and successful synthetic proofs reused. Tiny synthetic archive does not substitute for actual future queue/source/launch admission. Historical failure and all qualification limits remain unchanged.'}
    output = reader.HERE / 'e2b-grpo-reboot-committed-readout-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'path': str(output), 'sha256': reader.sha(output), 'checks': len(checks), 'seconds': report['seconds']}))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    main()
