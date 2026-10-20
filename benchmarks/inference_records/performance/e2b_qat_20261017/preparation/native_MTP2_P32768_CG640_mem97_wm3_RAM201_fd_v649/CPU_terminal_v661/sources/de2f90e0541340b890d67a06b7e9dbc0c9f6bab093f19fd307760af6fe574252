from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import inference_adk_qat_retention_run as driver

HERE=Path(__file__).resolve().parent
ALIASES={'retain_and_audit_v660_RAM201.py':'retain_and_audit_RAM201_v650.py',
         'retain_and_audit_v661_RAM201_failure.py':'retain_RAM201_failure_v651.py'}


class AuditEntrypoints(unittest.TestCase):
    def test_actual_launcher_accepts_alias_and_preserves_completion_artifacts(self):
        for name in ALIASES:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);record=root/'record';record.mkdir()
                for artifact in ('episode_evidence_index.json','context_occupancy_audit.json'):
                    (record/artifact).write_text('{}\n')
                audit=SimpleNamespace(RUN=root/'unexecuted-run',RECORD=record)
                with patch.object(driver.runpy,'run_path',return_value=dict(audit=audit)) as delegate:
                    driver.run(HERE/name,root/'output')
                delegate.assert_called_once_with(str(HERE/name),run_name='__main__')
                self.assertTrue((root/'output/completion.json').is_file())

    def test_old_names_still_fail_before_any_audit_or_output(self):
        for name in ALIASES.values():
            with self.subTest(name=name),tempfile.TemporaryDirectory() as temporary:
                output=Path(temporary)/'output'
                with self.assertRaisesRegex(ValueError,'explicitly pinned audit'):
                    driver.run(HERE/name,output)
                self.assertFalse(output.exists())

    def test_alias_delegates_exact_original_body_and_propagates_failures(self):
        for alias,original in ALIASES.items():
            with self.subTest(alias=alias):
                sentinel=object();namespace=dict(__file__=str(HERE/alias))
                with patch.object(driver.runpy,'run_path',return_value=dict(audit=sentinel)) as delegate:
                    exec(compile((HERE/alias).read_text(),str(HERE/alias),'exec'),namespace)
                delegate.assert_called_once_with(str(HERE/original),run_name='__main__')
                self.assertIs(namespace['audit'],sentinel)
                with patch.object(driver.runpy,'run_path',side_effect=AssertionError('strict rejection')):
                    with self.assertRaisesRegex(AssertionError,'strict rejection'):
                        exec(compile((HERE/alias).read_text(),str(HERE/alias),'exec'),dict(__file__=str(HERE/alias)))


if __name__=='__main__':
    unittest.main()
