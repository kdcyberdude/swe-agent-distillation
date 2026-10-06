"""Bounded CPU fixtures for actual generated parent seams; no payload/live reads."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v1 as parent
import native_CURRENT_shared_MLP_stream_update_v1 as entry


class CPU(unittest.TestCase):
    def args(self, arm='baseline'):
        identity = parent.IDENTITIES[arm][0]
        return SimpleNamespace(controlled_arm=arm, id=identity, execute=False,
            rollouts=LAB / 'CPU_fixture_rollouts.json', provenance=LAB / 'CPU_fixture_proof.json',
            native_current_values=LAB / 'CPU_fixture_native.json', resume=LAB / 'CPU_fixture_P4',
            resume_compatibility=None, runtime_manifest=LAB / 'CPU_fixture_recipe.json',
            policy_version='native-p4', next_policy_version='native-p5-controlled-proof',
            launch_review={'path':str(LAB / 'CPU_fixture_original_launch.json'),'sha256':'0'*64},
            learner_review={'path':str(LAB / 'CPU_fixture_original_learner.json'),'sha256':'0'*64},
            first_cycle={'path':str(LAB / 'CPU_fixture_original_cycle.json'),'sha256':'0'*64})

    def generated_build(self, arm):
        request = self.args(arm)
        recipe = {'independent_controlled_source_review': {'path': str(LAB / 'CPU_fixture_review.json'), 'sha256': '0'*64}}
        packet = {'source_sha256': {}}
        ready = {'status': 'complete_native_K6_strict_CPU_gate_pass', 'gate': {}, 'updates_before': 4,
            'CUDA_initialized': False, 'earned_original_CPU_gate': recipe['independent_controlled_source_review'],
            'runtime_contract': {'kind': 'ACTUAL_NEW_CONTRACT_fixture'}, 'original_resume_compatibility_payload': {'P4': True}}
        def load(path):
            if Path(path) == request.runtime_manifest: return recipe
            if Path(path).name == 'hardware.json': return {'gpus': [{'uuid': str(n)} for n in range(7)]}
            return packet
        def cpu(command, **kwargs):
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(command[1], parent.__file__)
            spec = json.loads(kwargs['input'])
            self.assertEqual(spec['controlled_arm'], arm)
            self.assertEqual(spec['runtime_manifest'], str(LAB / 'experiments' / request.id / 'manifest.json'))
            return SimpleNamespace(returncode=0, stdout=json.dumps(ready), stderr='')
        review = {'kind': 'resum_grpo_training_native_value_v6_source_review', 'status': 'pass', 'source_sha256': {}}
        with patch.object(parent.c, 'load', side_effect=load), patch.object(parent.c, 'checked', return_value=packet), \
                patch.object(parent.c, 'verify_pins'), patch.object(parent.p, 'sha', return_value='0'*64), \
                patch.object(parent, 'execution_review', return_value=review), patch.object(parent, 'capacity_gate', return_value={}), \
                patch.object(parent.gate, 'current_model', return_value=recipe['independent_controlled_source_review']), \
                patch.object(parent.gate, 'launch_review'), patch.object(parent.gate, 'learner_review'), \
                patch.object(parent.gate, 'first_cycle_gate', return_value={'source_and_raw_proofs': {}}), \
                patch.object(parent.gate, 'pinned', return_value={}), patch.object(parent.subprocess, 'run', side_effect=cpu), \
                patch.object(entry, 'selection', return_value={'changed_runtime_enabled': True, 'maximum_full_segment_tokens': 8534}), \
                patch.object(parent, 'candidate_source_gate') as candidate_gate:
            manifest, actual = parent.build(request)
        self.assertEqual(manifest['runtime_contract'], ready['runtime_contract'])
        resource = manifest['resource_request']
        self.assertEqual(resource['physical_gpu_indices'], list(range(6)))
        self.assertEqual(resource['ports'], [parent.IDENTITIES[arm][1]])
        self.assertEqual((resource['cpu_threads'], resource['host_ram_peak_gib_estimate'],
            resource['host_ram_reserve_gib'], resource['disk_output_quota_gib'], resource['timeout_seconds']), (24,160,32,8,10800))
        self.assertEqual(manifest['admission_registry'], str(LAB / 'experiments' / request.id / 'control_current_admissions_v1.json'))
        self.assertIn('--execute', manifest['command']); self.assertIn('--controlled-arm', manifest['command'])
        self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', manifest['command'])
        self.assertFalse(manifest['changed_profile32768_qualified'])
        self.assertFalse(manifest['source_graph_stable_across_six_updates'])
        self.assertEqual(candidate_gate.call_count, int(arm == 'candidate'))
        if arm == 'candidate':
            self.assertEqual(manifest['shared_gpu_builder_command'][1], parent.__file__)
            self.assertIn('no_shared_backing', manifest['fresh_execution_profile'])

    def test_actual_generated_both_arm_builds(self):
        for arm in ('baseline','candidate'): self.generated_build(arm)

    def test_recipe_gpu6_override_refuses_before_original_build(self):
        with patch.object(entry, 'selection', return_value={'changed_runtime_enabled': True}), \
                patch.object(parent.c, 'load', return_value={'resource_request': {'physical_gpu_indices': [6]}}), \
                patch.object(parent, '_outer_build') as build:
            with self.assertRaisesRegex(RuntimeError, 'Recipe cannot replace'): parent.build(self.args())
            build.assert_not_called()

    def test_long_fallback_before_manifest_registry_and_fast_runtime(self):
        request = self.args('candidate'); request.execute = True
        with patch.object(entry, 'selection', return_value={'changed_runtime_enabled': False}), \
                patch.object(parent, 'original_dispatch', side_effect=RuntimeError('ORIGINAL_PARENT')), \
                patch.object(parent.c, 'load') as load, patch.dict(sys.modules, {'native_CURRENT_shared_MLP_stream_runtime_v1': None}):
            with self.assertRaisesRegex(RuntimeError, 'ORIGINAL_PARENT'): parent.build(request)
            load.assert_not_called()

    def test_existing_registry_refuses_before_live_preflight(self):
        manifest = {'admission_registry': str(LAB / 'CPU_fixture_existing_registry.json')}
        with patch.object(Path, 'exists', return_value=True), patch.object(parent.c, 'live_preflight') as live:
            with self.assertRaisesRegex(RuntimeError, 'create-only'): parent.execute(manifest,{})
            live.assert_not_called()

    def test_direct_script_default_dry_from_real_directory(self):
        result = subprocess.run(['/usr/bin/python3', parent.__file__, '--controlled-arm','baseline',
            '--id', parent.IDENTITIES['baseline'][0]], cwd=LAB / 'orchestration', capture_output=True,
            text=True, timeout=30, env={**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'PYTHONDONTWRITEBYTECODE':'1',
            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(json.loads(result.stdout)['launch_admitted'])


if __name__ == '__main__': unittest.main()
