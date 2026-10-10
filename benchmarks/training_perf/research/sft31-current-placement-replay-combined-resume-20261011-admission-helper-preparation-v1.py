"""Default-off prepared ROOT-only Arm A source admission; no dispatch."""
import argparse,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ORIGINAL=HERE/'sft31-current-placement-matching-control-resume-20261011-admission-helper-preparation-v1.py'
raw=ORIGINAL.read_bytes()
if hashlib.sha256(raw).hexdigest()!='a3e0c281adcc1d21637cc3945ed920881a183df3e423de12c7e2691698be6ddb':raise ValueError('Successful exact-registry matching-control helper')
_original=raw.decode()
PACKET_PIN=dict(path=str(HERE/'sft31-current-placement-replay-combined-resume-20261011-combined-independent-source-review-v1.json'),bytes=162930,
    sha256='192080cbbefe800afd2b7daecce82251103808813ac33e680bdb8b4478b284d7')
CHANGES=(('sft31-current-placement-matching-control-resume-20261011-','sft31-current-placement-replay-combined-resume-20261011-'),
    ('root_exact_matching_control','root_exact_placement_replay_Arm_A'),
    ('independent-source-review-v1.json','combined-independent-source-review-v1.json'),
    ("    reviewed = independent['reviewed_source_sha256']",
     "    require(pin(packet_path) == PACKET_PIN and packet['packet']['prepare-integration-v1.json'] == pin(prep_path), 'Exact frozen packet review and PREP identity')\n    require(all(independent[key] == prep[key] for key in ('current_MLP_prerequisites', 'combined_actual_prerequisites', 'placement_prerequisites', 'gate_up_cache_prerequisites')), 'Exact independent helper four prerequisite maps')\n    reviewed = independent['reviewed_source_sha256']"),
    ('Complete published matching-control provider map','Complete published Arm A provider map'),
    ('root_fresh_ReadyV4_matching_control_Adam6_source_review_v1','root_fixed_placement_replay_Arm_A_Adam6_source_review_v1'),
    ("matching_control=prep['root_binding']['matching_control'],",
     "placement_prerequisites=prep['placement_prerequisites'], gate_up_cache_prerequisites=prep['gate_up_cache_prerequisites'], expected_cache_counts=prep['expected_cache_counts'],"),
    ('Fresh unprofiled original-assignment ReadyV4 warm/reset and genuine Adam1..6 control; exact six global batches, rank state and interval/energy contract retained. Actual fit/runtime/finite, matched accounting and every qualification remain held.',
     'Unprofiled Arm A fixed whole-example placement plus exact-input gate/up replay; original global batches/objective/state/Adam1..6 and native input VJP retained. New reduction cohort, fresh fit/runtime/finite/quality/comparable and sustained evidence remain held.'),
    ("'combined_actual_prerequisites': prep['combined_actual_prerequisites']}",
     "'combined_actual_prerequisites': prep['combined_actual_prerequisites'], 'placement_prerequisites': prep['placement_prerequisites'], 'gate_up_cache_prerequisites': prep['gate_up_cache_prerequisites']}"),
    ('Bounded fresh original-six matching control only; actual reader/finite, comparable timing/energy and all qualification remain held.',
     'Bounded original-six Arm A only; fresh fit/readout/finite, reduction cohort, matched timing/energy and all qualification remain held.'),
    ("'fused_attention', 'two_buffer_prefetch'):","'fused_attention', 'two_buffer_prefetch', 'hardware_aware_placement', 'gate_up_base_cache'):"),
    ('root_fresh_ReadyV4_matching_control_actual_CPU_admission_v1','root_fixed_placement_replay_Arm_A_actual_CPU_admission_v1'),
    ("if __name__ == '__main__':\n    main()",
     "if __name__ == '__main__':\n    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');args=parser.parse_args()\n    if args.admit:main()\n    else:print('{\"default_off\":true,\"actual_admission\":false,\"GPU_calls\":0}')"))
_source=_original
for before,after in CHANGES:
    if _source.count(before)!=1 or after in _source:raise ValueError('One exact helper preparation seam '+before[:80])
    _source=_source.replace(before,after,1)
_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
if _inverse!=_original:raise ValueError('Whole successful helper inverse; exact AP registry preserved')
exec(compile(_source,__file__+':successful_helper_joint_prerequisites_and_explicit_defaultoff_inverse','exec'),globals())
