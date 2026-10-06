"""Actual reboot identity and unchanged namespace/export refusal paths, CPU only."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import resume_head_updated_acting_actor_parent_v3 as actor


class UpdatedCurrentBoot(unittest.TestCase):
    def test_actual_current_model_identity_replaces_stale_device_receipt(self):
        actor.configure_namespace('RESUMHEADUPDATEDBOOTCPUA', 8044)
        receipt = actor.model_identity()
        self.assertEqual(receipt['boot_id'], Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        self.assertEqual(actor.sha(actor.MODEL_RECEIPT), 'e8c8ae80fa94af816d463bb8bf1839286a4808501324d8315b5f71b504927ab0')
        stale = actor.LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
        old = actor.load(stale)
        self.assertEqual(old['sha256'], receipt['sha256'])
        self.assertNotEqual(old['current_file_identity']['device'], receipt['current_file_identity']['device'])
        with patch.object(actor, 'MODEL_RECEIPT', stale):
            with self.assertRaises(AssertionError): actor.model_identity()
            with self.assertRaises(AssertionError): actor.build()

    def test_namespaces_preserve_numeric_resources_and_require_real_export(self):
        for identity, port in (('RESUMHEADUPDATEDBOOTCPUA', 8044), ('RESUMHEADUPDATEDBOOTCPUB', 8045)):
            actor.configure_namespace(identity, port)
            template = actor.source_template()
            req = template['resource_request']
            self.assertEqual((template['id'], req['physical_gpu_indices'], req['ports'], req['timeout_seconds'],
                req['host_ram_peak_gib_estimate'], req['cpu_threads']), (identity, [0, 1, 5], [port], 12000, 64, 8))
            self.assertIsNone(template['actual_export_identity'])
            with self.assertRaises(AssertionError):
                actor.build()
            self.assertFalse(actor.OUT.exists()); self.assertFalse(actor.TMP.exists())
            self.assertEqual(actor.SITE, actor._boot_actor_source_v3.SITE)
            for name in ('main', 'worker', 'build', 'model_identity', 'configure_actual_export'):
                self.assertIs(getattr(actor, name).__globals__, actor.__dict__)


if __name__ == '__main__':
    unittest.main()
