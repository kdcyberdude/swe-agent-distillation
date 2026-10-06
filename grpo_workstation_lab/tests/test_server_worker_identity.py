"""Fixture-only checks for vLLM unit process and GPU continuity."""

import json
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from server_identity import MODEL, MODEL_PATH, expected_proc_argv
from server_worker_identity import SOURCE_FILES, capture, compare


class WorkerIdentityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.cg = self.root / "cgroup"
        (self.cg / "unit" / "worker").mkdir(parents=True)
        (self.cg / "unit" / "cgroup.procs").write_text("100\n")
        (self.cg / "unit" / "worker" / "cgroup.procs").write_text("101\n102\n")
        self.argv = [str(Path(sys.executable).parent / "vllm"), "serve", str(MODEL_PATH),
                     "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8021",
                     "--pipeline-parallel-size", "2", "--logprobs-mode", "raw_logprobs"]
        for pid, argv, subgroup in ((100, expected_proc_argv(self.argv), ""), (101, ["worker", "one"], "/worker"),
                                    (102, ["worker", "two"], "/worker")):
            directory = self.proc / str(pid)
            directory.mkdir(parents=True)
            (directory / "cmdline").write_bytes(("\0".join(argv) + "\0").encode())
            (directory / "stat").write_text(f"{pid} (vllm worker) " + " ".join(["1"] * 19 + [str(pid + 1000)]) + "\n")
            (directory / "cgroup").write_text(f"0::/unit{subgroup}\n")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"argv": self.argv, "model_path": str(MODEL_PATH),
                                           "vllm_version": "0.30.0"}))
        self.source = self.root / "vllm"
        for name in SOURCE_FILES:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.kwargs = dict(config_path=self.config, unit="new-vllm.service",
                           control_group="/unit", main_pid=100, active_state="active",
                           proc_root=self.proc, cgroup_root=self.cg,
                           compute_csv="GPU-one, 101\nGPU-two, 102\n",
                           expected_uuids=["GPU-one", "GPU-two"], expected_workers=2,
                           vllm_root=self.source, vllm_version="0.30.0",
                           models_response={"data": [{"id": MODEL, "root": str(MODEL_PATH)}]},
                           base_url="http://127.0.0.1:8021/v1")

    def test_stable_full_cgroup_and_gpu_workers(self):
        before = capture(**self.kwargs)
        after = capture(**self.kwargs)
        self.assertEqual(compare(before, after)["worker_count"], 2)
        self.assertFalse(before["loaded_bytes_verified"])
        self.assertEqual({p["pid"] for p in before["processes"]}, {100, 101, 102})
        self.assertEqual(next(p for p in before["processes"] if p["pid"] == 100)["argv"],
                         expected_proc_argv(self.argv))

    def test_rejects_restart_and_unmapped_gpu_worker(self):
        before = capture(**self.kwargs)
        stat = self.proc / "101" / "stat"
        stat.write_text(stat.read_text().replace("1101", "2101"))
        with self.assertRaisesRegex(ValueError, "changed"):
            compare(before, capture(**self.kwargs))
        with self.assertRaisesRegex(ValueError, "GPU worker"):
            capture(**(self.kwargs | {"compute_csv": "GPU-one, 101\nGPU-two, 999\n"}))

    def test_rejects_raw_mode_alias_and_cgroup_drift(self):
        config = json.loads(self.config.read_text())
        config["argv"][-1] = "processed_logprobs"
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "raw logprobs"):
            capture(**self.kwargs)
        self.config.write_text(json.dumps(config | {"argv": self.argv}))
        (self.proc / "102" / "cgroup").write_text("0::/other\n")
        with self.assertRaisesRegex(ValueError, "cgroup membership"):
            capture(**self.kwargs)

    def test_dynamic_model_card_fields_do_not_hide_model_drift(self):
        before = capture(**self.kwargs)
        after = copy.deepcopy(before)
        before["models_response"]["data"][0].update({
            "created": 1, "permission": [{"id": "grant-one", "created": 1, "allow_sampling": True}]})
        after["models_response"]["data"][0].update({
            "created": 2, "permission": [{"id": "grant-two", "created": 2, "allow_sampling": True}]})
        self.assertEqual(compare(before, after)["status"], "stable_process_configuration")
        after["models_response"]["data"][0]["root"] = "/wrong/checkpoint"
        with self.assertRaisesRegex(ValueError, "changed"):
            compare(before, after)


if __name__ == "__main__":
    unittest.main()
