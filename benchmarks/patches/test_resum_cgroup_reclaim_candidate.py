"""CPU-only checks for the unapplied first60 file-cache reclaim candidate."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


BENCHMARKS = Path(__file__).resolve().parents[1]
PATCH = BENCHMARKS / "patches/resum_cgroup_reclaim_candidate.patch"
TRAINER = BENCHMARKS / "resum_training.py"
GIB = 2**30


class CgroupReclaimCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        target = Path(cls.temp.name) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        shutil.copy2(TRAINER, target)
        if "def _diagnostic_reclaim_file_cache(" not in target.read_text():
            subprocess.run(["patch", "--batch", "--silent", "-d", cls.temp.name,
                            "-p1", "--input", str(PATCH)], check=True)
        spec = importlib.util.spec_from_file_location("resum_cgroup_reclaim_test", target)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_cgroup_reclaim_test", None)
        cls.temp.cleanup()

    def cgroup_files(self, *, write_error=None):
        state = {"current": 180 * GIB, "file": 62 * GIB, "writes": []}

        def read(path, *args, **kwargs):
            name = str(path)
            if name == "/proc/self/cgroup":
                return "0::/gemma-swe-resum-fsdp60-32k.service\n"
            if name == "/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service/memory.current":
                return str(state["current"])
            if name == "/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service/memory.stat":
                return (f"anon {100 * GIB}\nfile {state['file']}\nshmem {2 * GIB}\n"
                        f"file_dirty {1 * GIB}\nfile_writeback {1 * GIB}\n")
            raise AssertionError(name)

        def write(path, value, *args, **kwargs):
            self.assertEqual(str(path), "/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service/memory.reclaim")
            state["writes"].append(value)
            if write_error:
                state["current"] -= 20 * GIB
                state["file"] -= 20 * GIB
                raise write_error
            state["current"] -= 56 * GIB
            state["file"] -= 56 * GIB
            return len(value)

        return state, read, write

    def test_one_bounded_file_only_write_and_measurement(self):
        state, read, write = self.cgroup_files()
        with mock.patch.object(Path, "read_text", read), \
             mock.patch.object(Path, "write_text", write), \
             mock.patch.object(self.module, "_diagnostic_tightest_cgroup",
                               side_effect=lambda: (Path("/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service"),
                                                    (224 * GIB - state["current"]) / GIB)):

            result = self.module._diagnostic_reclaim_file_cache(56)
        self.assertEqual(state["writes"], [f"{56 * GIB} swappiness=0"])
        self.assertEqual(result["target_cgroup"],
                         "/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service")
        self.assertEqual(result["before"]["file_gib"], 62)
        self.assertEqual(result["before"]["anon_gib"], 100)
        self.assertEqual(result["before"]["current_gib"], 180)
        self.assertEqual(result["before"]["headroom_gib"], 44)
        self.assertEqual(result["after"]["file_gib"], 6)
        self.assertEqual(result["after"]["current_gib"], 124)
        self.assertEqual(result["after"]["headroom_gib"], 100)

    def test_request_capped_at_estimated_clean_file_and_eagain_logged(self):
        state, read, write = self.cgroup_files(write_error=BlockingIOError(11, "try again"))
        state["file"] = 10 * GIB
        with mock.patch.object(Path, "read_text", read), \
             mock.patch.object(Path, "write_text", write), \
             mock.patch.object(self.module, "_diagnostic_tightest_cgroup",
                               return_value=(Path("/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service"), 20)):

            result = self.module._diagnostic_reclaim_file_cache(56)
        self.assertEqual(state["writes"], [f"{6 * GIB} swappiness=0"])
        self.assertEqual(result["attempted_gib"], 6)
        self.assertIn("BlockingIOError", result["write_error"])
        self.assertEqual(result["after"]["current_gib"], 160)

    def test_no_finite_limit_never_writes(self):
        state, read, write = self.cgroup_files()
        with mock.patch.object(Path, "read_text", read), \
             mock.patch.object(Path, "write_text", write), \
             mock.patch.object(self.module, "_diagnostic_tightest_cgroup", return_value=None):

            with self.assertRaisesRegex(RuntimeError, "finite cgroup-v2"):
                self.module._diagnostic_reclaim_file_cache(56)
        self.assertEqual(state["writes"], [])

    def test_tightest_finite_ancestor_is_reclaim_target(self):
        current = Path("/sys/fs/cgroup/gemma-swe-resum-fsdp60-32k.service/child")
        parent = current.parent
        root = parent.parent

        def read(path, *args, **kwargs):
            if str(path) == "/proc/self/cgroup":
                return "0::/gemma-swe-resum-fsdp60-32k.service/child\n"
            if path == current / "memory.max":
                return "max"
            if path == parent / "memory.max":
                return str(224 * GIB)
            if path == parent / "memory.current":
                return str(180 * GIB)
            if path == root / "memory.max":
                return str(300 * GIB)
            if path == root / "memory.current":
                return str(200 * GIB)
            raise AssertionError(path)

        with mock.patch.object(Path, "read_text", read), \
             mock.patch.object(Path, "exists", return_value=True):
            self.assertEqual(self.module._diagnostic_tightest_cgroup(), (parent, 44))

    def test_rejects_broader_ancestor_without_write(self):
        state, read, write = self.cgroup_files()
        with mock.patch.object(Path, "read_text", read), \
             mock.patch.object(Path, "write_text", write), \
             mock.patch.object(self.module, "_diagnostic_tightest_cgroup",
                               return_value=(Path("/sys/fs/cgroup/user.slice"), 20)):
            with self.assertRaisesRegex(RuntimeError, "outside the first60 service"):
                self.module._diagnostic_reclaim_file_cache(56)
        self.assertEqual(state["writes"], [])

    def test_rank_zero_error_still_broadcasts_before_guard(self):
        import torch.distributed as dist
        with mock.patch.object(self.module, "_diagnostic_reclaim_file_cache",
                               side_effect=PermissionError("read only")), \
             mock.patch.object(dist, "get_rank", return_value=0), \
             mock.patch.object(dist, "broadcast") as broadcast, \
             mock.patch("builtins.print") as log:
            self.module._diagnostic_collective_file_cache_reclaim("cpu", 56)
        self.assertIn("PermissionError", json.loads(log.call_args.args[0])["error"])
        broadcast.assert_called_once()

    def test_flag_restricted_to_first60_isolated_32k(self):
        args = SimpleNamespace(group_checkpoint_four=False, rank=32, alpha=64,
                               chunked_lora_delta=False, fsdp_cpu_offload_first_layers=48,
                               probe_lengths="32768", memory_diagnostic=True, output=None,
                               min_host_available_gib=32, selected_tokens=256,
                               reclaim_file_cache_gib=56)
        with self.assertRaisesRegex(ValueError, "first60 isolated 32768"):
            self.module.gpu_probe(args)
        args.fsdp_cpu_offload_first_layers = 60
        args.reclaim_file_cache_gib = 57
        with self.assertRaisesRegex(ValueError, "0-56 GiB"):
            self.module.gpu_probe(args)


if __name__ == "__main__":
    unittest.main()
