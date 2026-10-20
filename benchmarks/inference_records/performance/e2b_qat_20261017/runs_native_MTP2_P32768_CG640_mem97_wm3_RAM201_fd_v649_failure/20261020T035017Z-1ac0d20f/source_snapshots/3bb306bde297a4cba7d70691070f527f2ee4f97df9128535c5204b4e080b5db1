"""A peer's backoff must not relabel an already configured compaction attempt."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip('google.adk')
source = os.environ.get('ADK_MONITOR_TEST_SOURCE') or str(Path(__file__).resolve().parents[1] / 'official_adk')
sys.path.insert(0, source)
from context_monitor import ContextMonitor, SummaryContextError, install


@pytest.fixture
def configured(tmp_path, monkeypatch):
    from google.adk.apps import compaction
    from google.adk.flows.llm_flows import compaction as flow
    async def check(**kwargs): return False
    async def summarize(**kwargs): return None
    monkeypatch.setattr(compaction, '_run_compaction_for_token_threshold_config', check)
    monkeypatch.setattr(flow, '_run_compaction_for_token_threshold_config', check)
    monkeypatch.setattr(compaction, '_summarize_events_with_trace', summarize)
    monitor = ContextMonitor(tmp_path / 'state', tmp_path, 'fixture', 32768, 24000)
    install(monitor)
    config = SimpleNamespace(token_threshold=24000)
    asyncio.run(compaction._run_compaction_for_token_threshold_config(config=config))
    assert config.token_threshold == 24000
    monitor.failure('another_worker_already_lowered_this_threshold', 24000)
    assert monitor.threshold() == 23000
    return monitor, compaction


def test_actor_guard_preserves_the_threshold_applied_before_a_peer_backoff(configured):
    monitor, _ = configured
    with pytest.raises(SummaryContextError):
        monitor.preflight(32550)
    assert monitor.threshold() == 23000


def test_provider_context_error_does_not_lower_the_same_old_attempt_twice(configured):
    monitor, _ = configured
    monitor.error(RuntimeError('maximum context length exceeded'), 32550)
    assert monitor.threshold() == 23000


def test_summary_records_its_configured_threshold_not_a_newer_peer_value(configured):
    monitor, compaction = configured
    asyncio.run(compaction._summarize_events_with_trace(events_to_compact=[]))
    rows = [json.loads(l) for l in (monitor.episode / 'compaction_monitor.jsonl').read_text().splitlines()]
    attempt = next(r for r in rows if r['type'] == 'summary_started')
    assert attempt['threshold'] == 24000
