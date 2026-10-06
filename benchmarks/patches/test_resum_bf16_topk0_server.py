"""CPU checks for the isolated #129 BF16 server plan."""

import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import resum_bf16_topk0_server as server


class ServerPlanTest(unittest.TestCase):
    def test_only_server_override_changes_and_provenance_is_frozen(self):
        old = json.loads(server.OLD_CONFIG.read_text())
        with patch.object(server, "inventory", return_value=old["gpu_inventory"]), \
                patch.object(server.importlib.metadata, "version", return_value="0.30.0"):
            config, manifest = server.profile()
        self.assertEqual(config["argv"], old["argv"] +
                         ["--override-generation-config", '{"top_k":0}'])
        self.assertEqual({key: value for key, value in config.items() if key != "argv"},
                         {key: value for key, value in old.items() if key != "argv"})
        self.assertEqual(manifest["parent_server_config_sha256"], server.sha(server.OLD_CONFIG))
        self.assertEqual(manifest["source_sha256"]["benchmarks/run_one.py"],
                         server.sha(server.ROOT / "benchmarks/run_one.py"))
        self.assertNotEqual(server.OUTPUT_ROOT, server.OLD_CONFIG.parent.parent)

    def test_written_config_matches_manifest(self):
        config_path, manifest_path = server.frozen_files()
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(hashlib.sha256(config_path.read_bytes()).hexdigest(),
                         manifest["server_config_sha256"])
        self.assertEqual(manifest["batch"], "base-rich-4079")
        self.assertEqual(Path(manifest["output_root"]), server.OUTPUT_ROOT)


if __name__ == "__main__":
    unittest.main()
