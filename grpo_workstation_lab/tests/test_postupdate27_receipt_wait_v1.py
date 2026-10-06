"""Focused asynchronous missing/partial publication and unchanged content gates."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G/'adapters'), str(G/'orchestration')]
MODULES = ('postupdate27_sync_probe_receipt_wait_v3', 'postupdate27_4090_sync_probe_receipt_wait_v2')


class ReceiptWait(unittest.TestCase):
    def test_real_delayed_partial_json_publication(self):
        for name in MODULES:
            module = importlib.import_module(name)
            with tempfile.TemporaryDirectory() as directory:
                output=Path(directory); receipt=output/'exact-receipt.json'
                manifest={'resource_request':{'artifact_root':str(output)}}
                response={'id':'known-external-id'}
                def publish():
                    time.sleep(.025); receipt.write_text('{')
                    time.sleep(.075); receipt.write_text('{"native":"known-native","all3PP":true}')
                def original_join(*args):
                    row=json.loads(receipt.read_text())
                    if row != {'native':'known-native','all3PP':True}: raise ValueError('wrong content')
                    return row
                worker=threading.Thread(target=publish); worker.start()
                with patch.object(module,'service_gate') as gate, patch.object(module.frozen,'join',side_effect=original_join):
                    self.assertEqual(module.join(manifest,{},response),{'native':'known-native','all3PP':True})
                    self.assertGreaterEqual(gate.call_count,3)
                worker.join()
                stored=list(output.glob('http-response-*.json'))
                self.assertEqual(len(stored),1)
                self.assertEqual(json.loads(stored[0].read_text()),{'request':{},'response':response})

    def test_wrong_content_and_expired_missing_are_not_accepted(self):
        for name in MODULES:
            module=importlib.import_module(name)
            for failure in (ValueError('wrong native/PP/adapter content'),FileNotFoundError('still missing')):
                with tempfile.TemporaryDirectory() as directory, patch.object(module,'service_gate') as gate, patch.object(module.frozen,'join',side_effect=failure) as join, patch.object(module,'WAIT_SECONDS',0):
                    with self.assertRaises(type(failure)):
                        module.join({'resource_request':{'artifact_root':directory}},{},{'id':'actual-external'})
                    self.assertEqual(join.call_count,1);self.assertEqual(gate.call_count,1)

    def test_only_run_destination_constant_changes_and_owner_gate_is_inherited(self):
        for name in MODULES:
            module=importlib.import_module(name); old=module.frozen.run.__code__;new=module.run.__code__
            self.assertEqual(old.co_code,new.co_code);self.assertEqual(old.co_names,new.co_names)
            changes=[(a,b) for a,b in zip(old.co_consts,new.co_consts) if a!=b]
            self.assertEqual(len(changes),1);self.assertEqual(changes[0][1],module.EXPERIMENT_ID)
            self.assertIs(module.service_gate,module.frozen.service_gate)
            self.assertIs(module._owner_gate,module.frozen._owner_gate)
            self.assertIs(module.actor,module.frozen.actor)
            self.assertEqual(module.WAIT_SECONDS,10)


if __name__ == '__main__':unittest.main()
