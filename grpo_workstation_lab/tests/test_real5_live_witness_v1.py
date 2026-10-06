"""Fake process, socket, GPU and Docker inventories; no live system calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import real5_live_witness_v1 as witness


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.cg = self.root / "cgroup"
        self.unitcg = "/test.service"
        (self.cg / "test.service").mkdir(parents=True)
        (self.cg / "test.service/cgroup.procs").write_text("100\n101\n102\n103\n")
        self.cli = self.root / "vllm"
        self.cli.write_text("#!/usr/bin/python3\n")
        self.argv = [str(self.cli), "serve", str(witness.MODEL_PATH),
                     "--served-model-name", witness.MODEL, "--host", "127.0.0.1", "--port", "8021",
                     "--pipeline-parallel-size", "3", "--logprobs-mode", "raw_logprobs",
                     "--enable-lora", "--max-lora-rank", "32"]
        self.config = self.root / "server.json"
        self.config.write_text(json.dumps({"argv": self.argv, "model_path": str(witness.MODEL_PATH)}))
        for pid, ticks in ((100, 1000), (101, 1001), (102, 1002), (103, 1003)):
            d = self.proc / str(pid)
            d.mkdir(parents=True)
            args = ["/usr/bin/python3", *self.argv] if pid == 100 else ["python", "worker"]
            (d / "cmdline").write_bytes(b"\0".join(x.encode() for x in args) + b"\0")
            (d / "stat").write_text(f"{pid} (name) " + " ".join(["0"] * 19 + [str(ticks)]) + "\n")
            (d / "cgroup").write_text("0::/test.service\n")
        self.uuids = ["GPU-a", "GPU-b", "GPU-c"]
        self.system = "ActiveState=active\nControlGroup=/test.service\nInvocationID=abc\nMainPID=100\n"
        self.compute = "GPU-a, 101\nGPU-b, 102\nGPU-c, 103\n"
        self.socket = 'LISTEN 0 1024 127.0.0.1:8021 0.0.0.0:* users:(("vllm",pid=100,fd=3))\n'
        def command(argv):
            if argv[0] == "systemctl": return self.system
            if argv[0] == "nvidia-smi": return self.compute
            if argv[0] == "ss": return self.socket
            raise AssertionError(argv)
        self.capture = witness.ServiceWitness(unit="test.service", config_path=self.config,
                         base_url="http://127.0.0.1:8021/v1", expected_gpu_uuids=self.uuids,
                         proc_root=self.proc, cgroup_root=self.cg, command=command)

    def test_exact_live_binding_and_three_workers(self):
        result = self.capture()
        self.assertTrue(result["observed_live"])
        self.assertFalse(result["resident_weight_identity_verified"])
        self.assertEqual(len(result["workers"]), 3)
        self.assertEqual(result["endpoint_owner_pid"], 100)
        self.assertEqual(self.capture()["workers"], result["workers"])

    def test_wrong_model_or_adapter_config_fails(self):
        config = json.loads(self.config.read_text())
        config["model_path"] = "/different"
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "server endpoint"):
            self.capture()
        config["model_path"] = str(witness.MODEL_PATH)
        config["argv"] += ["--lora-modules", "unwanted=/adapter"]
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "server endpoint"):
            self.capture()

    def test_worker_restart_or_port_owner_drift_fails(self):
        self.capture()
        self.compute = "GPU-a, 102\nGPU-b, 101\nGPU-c, 103\n"
        with self.assertRaises(ValueError): self.capture()
        self.compute = "GPU-a, 101\nGPU-b, 102\nGPU-c, 103\nGPU-extra, 100\n"
        with self.assertRaisesRegex(ValueError, "unexpected GPU worker"):
            self.capture()
        self.compute = "GPU-a, 101\nGPU-b, 102\nGPU-c, 103\n"
        self.socket = 'LISTEN 0 1024 127.0.0.1:8021 0.0.0.0:* users:(("vllm",pid=999,fd=3))\n'
        with self.assertRaisesRegex(ValueError, "endpoint owner"):
            self.capture()


class DockerTest(unittest.TestCase):
    def test_owned_orphan_and_ambiguous_task_name_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            group = Path(directory) / "group"
            cid = "a" * 64
            inventory = []
            def command(argv):
                if argv[1] == "ps": return "" if not inventory else cid + "\n"
                return json.dumps(inventory)
            check = witness.DockerWitness(command=command)
            self.assertTrue(check(group))
            inventory.append({"Id": cid, "Name": "/agent-123-fastapi_14301",
                              "Mounts": [{"Source": str(group / "attempt_00/workspace")} ]})
            self.assertFalse(check(group))
            inventory[0]["Mounts"][0]["Source"] = "/other/workspace"
            with self.assertRaisesRegex(ValueError, "ambiguous group ownership"):
                check(group)
            inventory[0]["Name"] = "/unrelated"
            self.assertTrue(check(group))


if __name__ == "__main__": unittest.main()
