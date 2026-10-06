"""Independent CPU negatives; real runner hash gate with execution safely stubbed."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import torch
import paired_internal_validation_capture_v2 as capture
import launch_paired_internal_validation_parent_v2 as parent
import test_paired_internal_validation_model_path_v1 as fixtures

assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_initialized()


class FullFileHashBoundary(Exception): pass


util = importlib.util


def safe_spec(name, path):
    result = util.spec_from_file_location(name, path)
    loader = result.loader
    def load(module):
        loader.exec_module(module)
        module.main = lambda: module.validate_qat_updated_policy
    result.loader = SimpleNamespace(create_module=loader.create_module, exec_module=load)
    return result


with patch.dict(capture.run_frozen_entry.__globals__, {'importlib': SimpleNamespace(util=SimpleNamespace(
    spec_from_file_location=safe_spec, module_from_spec=util.module_from_spec))}):
    function = capture.run_frozen_entry(ROOT / 'benchmarks/run_one.py', run_name='__main__')

manifest = json.loads((LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER2/manifest.json').read_text())
argv = manifest['episodes'][0]['argv']
value = lambda flag: argv[argv.index(flag) + 1]
args = SimpleNamespace(model=value('--model'), harness=value('--harness'), history_mode=value('--history-mode'),
    capture_training_data=True, server_config=Path(value('--server-config')), base_url=value('--base-url'),
    context=int(value('--context')), served_model_alias=value('--served-model-alias'),
    policy_version=value('--policy-version'), policy_checkpoint=value('--policy-checkpoint'))
original = json.loads(args.server_config.read_text())
read = Path.read_text


def exercise(config):
    def altered(path, *positional, **kw):
        return json.dumps(config) if path == args.server_config else read(path, *positional, **kw)
    with patch.object(Path, 'read_text', altered), patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}), \
        patch.object(function.__globals__['hashlib'], 'sha256', side_effect=FullFileHashBoundary):
        function(args)


checks = []
missing = copy.deepcopy(original); missing.pop('model_path', None)
try: exercise(missing)
except FullFileHashBoundary: checks.append('absent_model_path_uses_exact_actual_argv_and_retains_fullhash_gate')
else: raise AssertionError('Missing path did not retain original full hash gate')
for label, field in (('explicit_empty_path', ''), ('explicit_null_path', None), ('explicit_wrong_path', '/CPU-wrong-base')):
    bad = copy.deepcopy(missing); bad['model_path'] = field
    try: exercise(bad)
    except (ValueError, TypeError): checks.append(label + '_refused')
    else: raise AssertionError(label + ' admitted')
bad = copy.deepcopy(missing); bad['argv'][2] = '/CPU-wrong-actual-argv-base'
try: exercise(bad)
except ValueError: checks.append('missing_field_wrong_actual_argv_refused')
else: raise AssertionError('Wrong actual model argv admitted')

new, _ = fixtures.PairedModelPathCPU().manifest()
for label in ('seed', 'attempt_omission', 'mixed_old_runner', 'collector_window'):
    bad = copy.deepcopy(new)
    if label == 'seed': bad['episodes'][0]['seed'] += 1
    elif label == 'attempt_omission': bad['episodes'].pop()
    elif label == 'mixed_old_runner': bad['episodes'][0]['argv'][1] = str(parent._paired_parent_source_v2.RUNNER)
    else: bad['resource_request']['timeout_seconds'] = 9899
    try: parent.v.manifest_gate(bad)
    except ValueError: checks.append(label + '_refused')
    else: raise AssertionError(label + ' admitted')

with patch.object(parent.first, 'review_gate', return_value={'reviewed_packet': {'path': 'CPU-wrong', 'sha256': 'a' * 64}}), \
    patch.object(parent, '_original_bind_live_v2', side_effect=AssertionError('Must refuse before live/service gate')):
    try: parent.bind_live(new)
    except ValueError: checks.append('wrong_reviewed_packet_refused_before_original_live_gate')
    else: raise AssertionError('Wrong review packet admitted')

assert not torch.cuda.is_initialized()
print(json.dumps({'status': 'pass', 'checks': checks, 'CUDA_initialized': False,
    'full_model_bytes_reread': False, 'GPU_HTTP_Docker_services_leases': 0,
    'scope': 'Independent CPU validator/protocol negatives; final-six evaluation remains unadmitted.'}))
