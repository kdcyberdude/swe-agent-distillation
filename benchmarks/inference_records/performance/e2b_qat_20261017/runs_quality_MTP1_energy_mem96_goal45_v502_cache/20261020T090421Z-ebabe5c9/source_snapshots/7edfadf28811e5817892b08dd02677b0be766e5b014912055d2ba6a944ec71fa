"""Observe ADK campaign windows without changing model requests or arithmetic."""
import csv
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

from inference_bench import write
from inference_adk_profile_probe import GROUPS, NSYS
from telemetry import Sampler


def clocks():
    return dict(monotonic_ns=time.monotonic_ns(), realtime_ns=time.time_ns(),
                monotonic_raw_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))


def parse_metrics(text):
    """Keep label identities; histogram sum/count and counters remain distinct."""
    rows = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        match = re.fullmatch(r'(vllm:[^{\s]+(?:\{.*\})?)\s+(\S+)(?:\s+\S+)?', line)
        if match:
            rows[match[1]] = float(match[2])
    return rows


class ServerSamples:
    def __init__(self, path, port):
        self.path, self.url = path, f'http://127.0.0.1:{port}/metrics'
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def capture(self):
        before = clocks()
        try:
            with urlopen(self.url, timeout=2) as response:
                raw = response.read().decode()
            row = dict(before=before, after=clocks(), metrics=parse_metrics(raw), raw=raw)
        except Exception as error:
            row = dict(before=before, after=clocks(), error=f'{type(error).__name__}: {error}')
        with self.path.open('a') as output:
            output.write(json.dumps(row) + '\n')

    def run(self):
        while not self.stop.is_set():
            self.capture()
            self.stop.wait(1)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError('Server metric sampler did not stop')
        self.capture()


class HardwareCollectors:
    def __init__(self, directory):
        self.directory, self.processes, self.logs = directory, {}, {}

    def start(self):
        for name, devices in GROUPS.items():
            # A profiler and its child sleep both have finite lifetimes even if
            # the campaign controller is killed before its finally block.
            command = [str(NSYS), 'profile', '--sample=none', '--cpuctxsw=none', '--trace=none',
                '--gpu-metrics-devices=' + ','.join(map(str, devices)), '--gpu-metrics-set=' + name,
                '--gpu-metrics-frequency=100', '--duration=1260', '--export=sqlite',
                '--after-collection-start=' + shlex.join([sys.executable, str(Path(__file__).resolve()),
                    '--collector-ready', str(self.directory / f'{name}.ready.json')]),
                '--output=' + str(self.directory / name), '/usr/bin/sleep', '1260']
            write(self.directory / f'{name}.command.json', command)
            self.logs[name] = (self.directory / f'{name}.log').open('w')
            self.processes[name] = subprocess.Popen(command, stdout=self.logs[name], stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 45
        while not all((self.directory / f'{name}.ready.json').exists() for name in GROUPS):
            if any(p.poll() is not None for p in self.processes.values()) or time.monotonic() >= deadline:
                raise RuntimeError('Hardware collector did not reach its start callback')
            time.sleep(.1)

    def close(self):
        codes = {}
        for process in self.processes.values():
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 55
        for name, process in self.processes.items():
            try:
                codes[name] = process.wait(timeout=max(.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                codes[name] = process.wait()
            self.logs[name].close()
        write(self.directory / 'collector_exit.json', codes)


def wait_for_samples(directory, uuids, timeout=10):
    """Establish cumulative energy and metric witnesses before the campaign clock."""
    deadline = time.monotonic() + timeout
    while True:
        boards, server = directory / 'boards.csv', directory / 'server_metrics.jsonl'
        if boards.exists() and server.exists():
            with boards.open() as stream:
                observed = {row['uuid'] for row in csv.DictReader(stream)}
            rows = server.read_text().split('\n')[:-1]
            if observed == set(uuids) and rows and 'metrics' in json.loads(rows[-1]):
                return
        if time.monotonic() >= deadline:
            raise RuntimeError('Observers did not sample every GPU and the serving metrics before timing')
        time.sleep(.02)


def observe_campaign(campaign, selected, config, directory, worker, uuids):
    metrics = directory / 'performance'
    metrics.mkdir(exist_ok=False)
    hardware = HardwareCollectors(metrics)
    board = server = None
    window = dict(collector_setup_before=clocks(), pid=os.getpid(),
        scope='Full ADK wall interval, including tool/setup/verification idle time. '
              'Nsight counters and NVML power are observations; busy percentage is not MFU.')
    first = True
    def clock():
        nonlocal first
        value = time.monotonic()
        if first:
            first = False
            window.update(start_monotonic=value, start_clocks=clocks())
            write(metrics / 'window.json', window)
        return value
    try:
        hardware.start()
        board = Sampler(metrics / 'boards.csv', uuids)
        server = ServerSamples(metrics / 'server_metrics.jsonl', config['port'])
        wait_for_samples(metrics, uuids)
        summary = campaign(selected, config, directory, worker, clock=clock)
        window['measured_seconds'] = summary['measured_minutes'] * 60
        window['end_monotonic'] = window['start_monotonic'] + window['measured_seconds']
        window['budget_exhausted'] = summary['budget_exhausted']
        return summary
    finally:
        window['cleanup_before'] = clocks()
        if server:
            server.close()
        if board:
            board.close()
        hardware.close()
        window['cleanup_after'] = clocks()
        write(metrics / 'window.json', window)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collector-ready', type=Path, required=True)
    write(parser.parse_args().collector_ready, clocks())
