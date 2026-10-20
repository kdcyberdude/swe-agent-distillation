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
    def __init__(self, directory, duration=660):
        self.directory, self.processes, self.logs = directory, {}, {}
        self.duration = duration

    def start(self):
        for name, devices in GROUPS.items():
            # A profiler and its child sleep both have finite lifetimes even if
            # the campaign controller is killed before its finally block.
            command = [str(NSYS), 'profile', '--sample=none', '--cpuctxsw=none', '--trace=none',
                '--gpu-metrics-devices=' + ','.join(map(str, devices)), '--gpu-metrics-set=' + name,
                '--gpu-metrics-frequency=100', f'--duration={self.duration}', '--export=sqlite',
                '--after-collection-start=' + shlex.join([sys.executable, str(Path(__file__).resolve()),
                    '--collector-ready', str(self.directory / f'{name}.ready.json')]),
                '--output=' + str(self.directory / name), '/usr/bin/sleep', str(self.duration)]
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
    hardware = HardwareCollectors(metrics, duration=max(660, int(config['minutes'] * 60) + 60))
    warmup = config.get('measurement_warmup_seconds', 0)
    board = server = None
    window = dict(collector_setup_before=clocks(), pid=os.getpid(),
        scope='Full ADK wall interval, including tool/setup/verification idle time. '
              'Nsight counters and NVML power are observations; busy percentage is not MFU.')
    first = True
    summary = None
    def clock():
        nonlocal first
        value = time.monotonic()
        if first:
            first = False
            window.update(campaign_start_monotonic=value, start_monotonic=value + warmup,
                          warmup_seconds=warmup, start_clocks=clocks())
            write(metrics / 'window.json', window)
        return value
    try:
        hardware.start()
        board = Sampler(metrics / 'boards.csv', uuids)
        server = ServerSamples(metrics / 'server_metrics.jsonl', config['port'])
        wait_for_samples(metrics, uuids)
        summary = campaign(selected, config, directory, worker, clock=clock)
        return summary
    except BaseException as error:
        window['campaign_error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        window['cleanup_before'] = clocks()
        # The campaign retains its timed summary even when a worker fails during
        # deadline cleanup. Preserve that interval without qualifying the run.
        if summary is None and (directory / 'summary.json').exists():
            summary = json.loads((directory / 'summary.json').read_text())
        if summary is not None and 'campaign_start_monotonic' in window:
            window['campaign_seconds'] = summary['measured_minutes'] * 60
            window['measured_seconds'] = max(0, window['campaign_seconds'] - warmup)
            window['end_monotonic'] = window['campaign_start_monotonic'] + window['campaign_seconds']
            window['budget_exhausted'] = summary['budget_exhausted']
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
