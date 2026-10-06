"""Dry parent dispatch cannot create a registry/unit/lease or admit missing proofs."""
from argparse import Namespace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'grpo_workstation_lab/orchestration'))
import launch_genuine_K6_engineering26_update_parent_v1 as update
import launch_genuine_K6_engineering26_restore_parent_v1 as restore

class DryRootTests(unittest.TestCase):
    def test_update_dry_has_exact_subset_distinct_manifest_artifacts_no_actions(self):
        args=Namespace(execute=False,backward_certificate=None,backward_certificate_sha256=None,
            engineering_review=None,engineering_review_sha256=None)
        with (patch.object(update.c,'live_preflight',side_effect=AssertionError('dry queried resources')),
             patch.object(update.c,'launch_owned',side_effect=AssertionError('dry launch')),
             patch.object(update.p,'create',side_effect=AssertionError('dry mutation'))):
            manifest,packet,template,worker=update.build(args)
        self.assertTrue(all(manifest['source_sha256'][k]==v for k,v in packet['source_sha256'].items()))
        self.assertEqual(template['exact_source_sha256'],packet['source_sha256'])
        self.assertEqual(manifest['resource_request']['timeout_seconds'],4500)
        self.assertEqual(manifest['resource_request']['ports'],[29768])
        self.assertFalse(manifest['canonical_matched_policy_qualified'])
        args.execute=True
        with self.assertRaisesRegex(RuntimeError,'Execute requires'):update.build(args)

    def test_restore_dry_retains_no_update_or_manifest_creation(self):
        with (patch.object(update.c,'live_preflight',side_effect=AssertionError('dry queried resources')),
             patch.object(update.c,'launch_owned',side_effect=AssertionError('dry launch')),
             patch.object(update.p,'create',side_effect=AssertionError('dry mutation'))):
            manifest=restore.build(False)
        self.assertEqual(manifest['kind'],'k6_engineering_restore_only_parent_manifest_v26')
        self.assertEqual(manifest['resource_request']['timeout_seconds'],1500)
        self.assertEqual(manifest['resource_request']['ports'],[29769])
        self.assertEqual(manifest['optimizer_steps'],0)
        self.assertFalse(manifest['canonical_matched_policy_qualified'])

if __name__=='__main__':unittest.main(verbosity=2)
