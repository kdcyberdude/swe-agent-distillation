"""Compare the last full functional study to the active native recipe without grading outputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = BASE / 'quality_MTP4_M32_query5_v411'
NEW = BASE / 'native_prefill32768_v527'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

old, new = read(OLD/'run_spec.json'), read(NEW/'run_spec.json')
quality = read(OLD/'closed_audit_v413.json')
protocol_path = BASE/'paired_accuracy_v36/research_protocol.json'
protocol = read(protocol_path)
assert quality['passed'] and quality['full_corpus_complete']
assert not quality['paired_quality_passed'] and not quality['promoted']
assert protocol['assessment']['noninferiority_margin_percentage_points'] == 0
assert not protocol['assessment']['positive_margin_authorized']
assert old['image_id'] == new['image_id'] and old['checkpoint_files'] == new['checkpoint_files']
assert old['assistant'] == new['assistant']
common = set(old['prepared_sources_sha256']) & set(new['prepared_sources_sha256'])
compute = sorted(name for name in common if name.startswith('inference_adk_qat_') and name.endswith('.py'))
assert compute and all(old['prepared_sources_sha256'][name] == new['prepared_sources_sha256'][name] for name in compute)
for base, spec in [(OLD,old),(NEW,new)]:
    assert all(sha(base/'prepared_sources'/name) == spec['prepared_sources_sha256'][name] for name in compute)
old_config, new_config = read(OLD/'prepared_sources/run-config.json'), read(NEW/'prepared_sources/run-config.json')
a, b = old_config['vllm_extra_args'][:], new_config['vllm_extra_args'][:]
slot = a.index('--max-num-batched-tokens')+1
assert a[slot]=='8192' and b[slot]=='32768'
b[slot]='8192'; assert a==b
changed_config_fields = sorted(key for key in set(old_config)|set(new_config) if old_config.get(key)!=new_config.get(key))
source_differences = sorted(name for name in common if old['prepared_sources_sha256'][name]!=new['prepared_sources_sha256'][name])
inputs = [Path(__file__),OLD/'run_spec.json',NEW/'run_spec.json',OLD/'closed_audit_v413.json',
    OLD/'prepared_sources/run-config.json',NEW/'prepared_sources/run-config.json',protocol_path]
proof = dict(passed=True,checkpoint_file_specs_identical=True,assistant_specs_identical=True,
    image_id_identical=True,target_compute_helpers_identical=len(compute),
    compute_helpers_sha256={name:new['prepared_sources_sha256'][name] for name in compute},
    common_source_differences=source_differences,changed_config_fields=changed_config_fields,
    only_serving_flag_difference=dict(name='--max-num-batched-tokens',old=8192,new=32768),
    old_full_quality_examples=quality['examples'],old_scores=quality['scores'],
    old_zero_margin_quality_passed=False,old_quality_promoted=False,
    quality_protocol=protocol['protocol'],quality_assessment=protocol['assessment'],
    input_sha256={str(path):sha(path) for path in inputs},
    scope='Source/spec identity only, not fresh model-byte verification, execution of current '
        'quality requests, output equivalence, accuracy non-inferiority or performance promotion. '
        'The same image/checkpoint/assistant and all target compute helpers match the latest full '
        'functional study. Host wrappers/input setup and scheduling budget differ. Batch shape, '
        'queue order and deadlines may change outcomes; source equality cannot qualify quality. '
        'The original zero-margin simultaneous per-benchmark contract remains inconclusive; '
        'do not substitute the unrelated legacy all-old-correct sustained helper. Selected-best '
        'matched quality and independent task-level evidence remain required. No model call, '
        'grader, answer or HumanEval test payload is read or exposed by this comparison.')
with (HERE/'source_bridge.json').open('x') as stream:
    stream.write(json.dumps(proof,indent=2)+'\n')
print(json.dumps(dict(compute_helpers_identical=len(compute),source_differences=source_differences,
    changed_config_fields=changed_config_fields,quality_qualified=False),indent=2))
