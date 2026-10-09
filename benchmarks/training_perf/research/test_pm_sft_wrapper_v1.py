"""CPU-only lock/process/rendezvous proofs; no trainer, CUDA, NVML or GPU calls."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pm_control", HERE / "pm_sft_controller_v1.py")
control = importlib.util.module_from_spec(spec); spec.loader.exec_module(control)
rank_spec = importlib.util.spec_from_file_location("pm_rank", HERE / "pm_sft_rank_v1.py")
rank = importlib.util.module_from_spec(rank_spec); rank_spec.loader.exec_module(rank)


def leases(directory):
    (directory / "gpu-leases").mkdir()
    paths = [directory / "lease.lock", directory / "gpu-leases/GPU-test.lock"]
    fds = [os.open(p, os.O_CREAT | os.O_RDWR, 0o600) for p in paths]
    for index, fd in enumerate(fds):
        fcntl.flock(fd, fcntl.LOCK_SH if index == 0 else fcntl.LOCK_EX)
    return paths, fds


def conflict(path):
    with path.open("r") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


class WrapperTests(unittest.TestCase):
    def test_actual_inherited_lock_lifetime_and_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); paths, fds = leases(base)
            body = "import importlib.util,json,time;from pathlib import Path;" + \
                f"s=importlib.util.spec_from_file_location('c',{str(HERE/'pm_sft_controller_v1.py')!r});m=importlib.util.module_from_spec(s);s.loader.exec_module(m);" + \
                f"print(json.dumps(m.inherited_leases(Path({str(base)!r}),['GPU-test'])),flush=True);time.sleep(30)"
            child = subprocess.Popen([sys.executable, "-c", body], pass_fds=tuple(fds), stdout=subprocess.PIPE, text=True, start_new_session=True)
            try:
                found = json.loads(child.stdout.readline())
                self.assertEqual(set(found), set(map(str, paths)))
                for fd in fds: os.close(fd)
                self.assertTrue(all(conflict(p) for p in paths))
            finally:
                control.stop(child); child.stdout.close()
            self.assertFalse(any(conflict(p) for p in paths))

    def test_unlocked_descriptor_rejected_without_acquiring(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); paths, fds = leases(base)
            try:
                fcntl.flock(fds[1], fcntl.LOCK_UN)
                with self.assertRaisesRegex(ValueError, "already-held"):
                    control.inherited_leases(base, ["GPU-test"])
                self.assertFalse(conflict(paths[1]))
            finally:
                for fd in fds: os.close(fd)

    def test_owner_scope_and_new_graphics_compute_rejection(self):
        def snapshot(owners, active=None):
            return {"gpus": {2: {"uuid": control.UUIDS[2], "owners": owners}}, "active_lab_jobs": active or []}
        expected = [{"pid": 10, "type": "G"}, {"pid": 11, "type": "C"}, {"pid": 12, "type": "C"}]
        control.owner_gate(snapshot(expected), 2, {10}, {11}, 12)
        for extra in [{"pid": 13, "type": "G"}, {"pid": 13, "type": "C"}, {"pid": 10, "type": "C"}]:
            with self.assertRaises(ValueError):
                control.owner_gate(snapshot(expected + [extra]), 2, {10}, {11}, 12)
        with self.assertRaises(ValueError):
            control.owner_gate(snapshot(expected, ["legacy-active"]), 2, {10}, {11}, 12)

    def test_real_resource_affinity_and_tiny_budget_fail_closed(self):
        cores = os.sched_getaffinity(0)
        valid = control.resource_gate(os.getpid(), None, cores)
        self.assertGreater(valid["rss_bytes"], 0)
        for kwargs in [{"rss_cap": 1}, {"cpu_cap": 0}]:
            with self.assertRaisesRegex(ValueError, "budget"):
                control.resource_gate(os.getpid(), None, cores, **kwargs)
        with self.assertRaisesRegex(ValueError, "affinity|allocation"):
            control.process_usage(os.getpid(), set())

    def test_aggregate_collection_rss_includes_live_child(self):
        process = subprocess.Popen([sys.executable, "-c", "import time;x=bytearray(16*1024**2);print('ready',flush=True);time.sleep(30)"],
            stdout=subprocess.PIPE, text=True, start_new_session=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), "ready")
            cores = os.sched_getaffinity(0)
            own, _ = control.process_usage(os.getpid(), cores)
            both = control.resource_gate(os.getpid(), process, cores)
            self.assertGreater(both["rss_bytes"], own + 16 * 1024**2)
            with self.assertRaisesRegex(ValueError, "budget"):
                control.resource_gate(os.getpid(), process, cores, rss_cap=own + 1024**2)
        finally:
            control.stop(process); process.stdout.close()

    def test_collector_overflow_multipass_and_missing_drain_rejected(self):
        rows = [{"type": "config", "num_passes": 1, "availability_verified_on_device": True},
            {"type": "summary", "incomplete_trailing_samples": 0},
            {"type": "decode", "return_code": 0, "overflow": 0, "stop_reason": 2},
            {"type": "sampling_disabled", "success": True}]
        control.collector_gate(rows)
        for index, key, value in [(0, "num_passes", 2), (1, "incomplete_trailing_samples", 1),
                                  (2, "overflow", 1), (2, "stop_reason", 1), (2, "return_code", 1), (3, "success", False)]:
            mutated = [dict(r) for r in rows]; mutated[index][key] = value
            with self.assertRaises(ValueError): control.collector_gate(mutated)

    def test_timeout_kills_whole_cpu_child_group(self):
        body = "import signal,subprocess,sys,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);" + \
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);print(p.pid,flush=True);time.sleep(30)"
        process = subprocess.Popen([sys.executable, "-c", body], stdout=subprocess.PIPE, text=True, start_new_session=True)
        pid = int(process.stdout.readline())
        began = time.monotonic()
        try: control.stop(process)
        finally: process.stdout.close()
        self.assertLess(time.monotonic() - began, 3)
        stat = Path(f"/proc/{pid}/stat")
        try:
            self.assertEqual(stat.read_text().rsplit(")", 1)[1].split()[0], "Z")
        except (FileNotFoundError, ProcessLookupError):
            pass

    def test_six_cpu_ranks_pause_until_shared_ready_and_mark_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); sync = base / "sync"; sync.mkdir(); output = base / "output"; output.mkdir()
            worker = base / "fake_worker.py"
            worker.write_text('''import argparse,json,os,time
from pathlib import Path
from types import SimpleNamespace
class BoardEnergy:
    def snapshot(self): return {"monotonic_seconds": time.perf_counter()}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output");a=p.parse_args()
    torch=SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda:123,memory_reserved=lambda:456,synchronize=lambda:None))
    dist=SimpleNamespace(barrier=lambda:None)
    energy=BoardEnergy();rows=[]
    for repetition in range(2):
        start=energy.snapshot()
        phase=energy.snapshot()
        stop=energy.snapshot()
        rows.append(repetition)
    if os.environ["LOCAL_RANK"]=="0":
        (Path(a.output)/"result.json").write_text(json.dumps({"normal_worker_value":42}))
''')
            config = {"token": "cpu-proof", "uuids": control.UUIDS, "repetition": 1, "worker_sha256": control.sha(worker)}
            control.write(sync / "config.json", config)
            body = "import importlib.util,sys;from pathlib import Path;" + \
                f"s=importlib.util.spec_from_file_location('r',{str(HERE/'pm_sft_rank_v1.py')!r});m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.WORKER=Path({str(worker)!r});" + \
                f"sys.argv=['rank','--worker-sha256',{control.sha(worker)!r},'--','--output',{str(output)!r}];m.main()"
            children = [subprocess.Popen([sys.executable, "-c", body], env={**os.environ, "LOCAL_RANK": str(r), "WORLD_SIZE": "6",
                "CUDA_VISIBLE_DEVICES": ",".join(control.UUIDS), "PM_SFT_CONTROL_DIR": str(sync)}, start_new_session=True) for r in range(6)]
            try:
                deadline = time.monotonic() + 10
                while control.rank_records(sync, "ready", config) is None:
                    if time.monotonic() >= deadline or any(p.poll() is not None for p in children): self.fail("CPU rank failed before rendezvous")
                    time.sleep(.02)
                self.assertFalse(list(sync.glob("*.start.json")))
                control.write(sync / "release.json", {"token": config["token"], "status": "ready"})
                self.assertTrue(all(p.wait(timeout=5) == 0 for p in children))
                self.assertEqual(len(control.rank_records(sync, "start", config)), 6)
                self.assertEqual(len(control.rank_records(sync, "stop", config)), 6)
                result = json.loads((output / "result.json").read_text())
                self.assertEqual(result["normal_worker_value"], 42)
                self.assertTrue(result["diagnostic_timing"])
            finally:
                for process in children: control.stop(process)

    def test_separate_registered_rank_session_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            process = subprocess.Popen([sys.executable, "-c", "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('ready',flush=True);time.sleep(30)"],
                stdout=subprocess.PIPE, text=True, start_new_session=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                fields = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()
                control.write(base / "rank0.boot.json", {"token": "test", "rank": 0, "pid": process.pid,
                    "pgid": os.getpgid(process.pid), "proc_start_ticks": int(fields[19])})
                control.stop_rank_groups(base, {"token": "test"}, os.getpid())
                self.assertEqual(process.wait(timeout=2), -9)
            finally:
                control.stop(process); process.stdout.close()

    def test_pinned_worker_boundary_and_excluded_gpu6(self):
        anchors = rank.boundary_lines(control.WORKER.read_text())
        self.assertLess(anchors["start"], anchors["stop"])
        command = [sys.executable, str(HERE / "pm_sft_controller_v1.py"), "--selected-gpu", "6", "--worker-sha256", control.sha(control.WORKER), "--output", "/tmp/not-created-pm-plan", "--", "--model", "31b"]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid choice: 6", result.stderr)

    def test_missing_lease_real_entry_rejects_before_gpu_sensing_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            cores = sorted(os.sched_getaffinity(0))
            self.assertGreaterEqual(len(cores), 2)
            output = Path(directory) / "never-created"
            command = [sys.executable, str(HERE / "pm_sft_controller_v1.py"), "--run", "--selected-gpu", "2",
                "--collector-cores", str(cores[0]), "--trainer-cores", str(cores[1]),
                "--worker-sha256", control.sha(control.WORKER), "--output", str(output), "--", "--model", "31b"]
            result = subprocess.run(command, capture_output=True, text=True, close_fds=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(control.UUIDS)})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already-held inherited", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__": unittest.main()
