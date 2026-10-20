"""Persistent, process-safe compaction backoff for local ADK experiments."""
from contextvars import ContextVar
import fcntl
import json
from pathlib import Path
import time


SUMMARY = ContextVar('adk_summary_attempt', default=None)


class SummaryContextError(RuntimeError):
    pass


class ContextMonitor:
    def __init__(self, directory, episode, model, context_length, initial_threshold):
        self.directory, self.episode = Path(directory), Path(episode)
        self.model, self.context_length, self.initial = model, context_length, initial_threshold
        self.directory.mkdir(parents=True, exist_ok=True)
        self.applied_threshold = self.threshold()

    def state(self, update=None):
        with (self.directory / 'state.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / 'state.json'
            value = json.loads(path.read_text()) if path.exists() else dict(
                model=self.model, context_length=self.context_length, threshold=self.initial,
                backoffs=0, successful_summaries=0, successes_since_backoff=0)
            if value['model'] != self.model or value['context_length'] != self.context_length:
                raise ValueError('Compaction state belongs to a different model/context')
            if not 1000 <= value['threshold'] <= self.initial:
                raise ValueError('Invalid learned compaction threshold')
            if update is not None:
                update(value)
            if not path.exists() or update is not None:
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(value, indent=2) + '\n')
                temporary.replace(path)
            return value

    def threshold(self):
        return self.state()['threshold']

    def record(self, **row):
        with (self.episode / 'compaction_monitor.jsonl').open('a') as output:
            output.write(json.dumps(dict(time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **row)) + '\n')

    def failure(self, reason, observed_threshold, **evidence):
        changed = False
        def lower(value):
            nonlocal changed
            # Concurrent failures from the same old threshold cause one step.
            if value['threshold'] >= observed_threshold and value['threshold'] > 1000:
                value['threshold'] = max(1000, value['threshold'] - 1000)
                value['backoffs'] += 1
                value['successes_since_backoff'] = 0
                changed = True
        value = self.state(lower)
        self.record(type='context_failure', reason=reason, attempted_threshold=observed_threshold,
                    next_threshold=value['threshold'], decreased=changed, **evidence)
        return value['threshold']

    def preflight(self, prompt_tokens):
        attempt = SUMMARY.get()
        if prompt_tokens + 512 + 256 > self.context_length:
            self.failure('summary_input_exceeds_context_budget' if attempt is not None else 'actor_input_exceeds_context_budget',
                         attempt['threshold'] if attempt is not None else self.applied_threshold, prompt_tokens=prompt_tokens)
            kind = 'Summary' if attempt is not None else 'Actor'
            raise SummaryContextError(f'{kind} prompt leaves insufficient room inside the context ceiling')

    def error(self, error, prompt_tokens):
        message = str(error).lower()
        if any(term in message for term in ('maximum context length', 'context_length_exceeded', 'context window')):
            attempt = SUMMARY.get()
            self.failure('provider_context_rejection', attempt['threshold'] if attempt else self.applied_threshold,
                         prompt_tokens=prompt_tokens, error=type(error).__name__)

    def response(self, response, prompt_tokens):
        attempt = SUMMARY.get()
        if attempt is None:
            return
        usage = getattr(response, 'usage', None)
        choices = getattr(response, 'choices', [])
        reason = getattr(choices[0], 'finish_reason', None) if choices else None
        if usage is None:
            self.record(type='summary_unverified', reason='missing_usage', prompt_tokens=prompt_tokens)
            return
        actual_prompt, generated = usage.prompt_tokens, usage.completion_tokens
        if reason == 'length' or actual_prompt + generated > self.context_length:
            self.failure('summary_truncated' if reason == 'length' else 'summary_exceeds_context',
                attempt['threshold'], prompt_tokens=actual_prompt, generated_tokens=generated, finish_reason=reason,
                response=response.model_dump(mode='json'))
            raise SummaryContextError('Summary did not complete within the context ceiling')
        if reason != 'stop' or generated <= 0:
            self.record(type='summary_unverified', reason=reason, prompt_tokens=actual_prompt,
                        generated_tokens=generated)
            return
        attempt['verified'] = True
        attempt['usage'] = dict(prompt_tokens=actual_prompt, generated_tokens=generated,
                                combined_tokens=actual_prompt + generated, finish_reason=reason)

    def complete(self, attempt):
        def success(value):
            value['successful_summaries'] += 1
            if value['threshold'] == attempt['threshold']:
                value['successes_since_backoff'] += 1
        self.state(success)
        self.record(type='summary_completed', threshold=attempt['threshold'], **attempt['usage'])


def install(monitor):
    from google.adk.apps import compaction
    from google.adk.flows.llm_flows import compaction as flow

    original_check = compaction._run_compaction_for_token_threshold_config
    async def check(**kwargs):
        config = kwargs['config']
        if config is not None and config.token_threshold is not None:
            config.token_threshold = monitor.applied_threshold = monitor.threshold()
        return await original_check(**kwargs)
    compaction._run_compaction_for_token_threshold_config = check
    flow._run_compaction_for_token_threshold_config = check
    original_summary = compaction._summarize_events_with_trace
    async def summarize(**kwargs):
        attempt = dict(threshold=monitor.applied_threshold, verified=False)
        token = SUMMARY.set(attempt)
        monitor.record(type='summary_started', threshold=attempt['threshold'], event_count=len(kwargs['events_to_compact']))
        try:
            result = await original_summary(**kwargs)
            if result is None:
                monitor.record(type='summary_unverified', reason='no_compaction_event')
            elif attempt['verified']:
                monitor.complete(attempt)
            return result
        except Exception as error:
            # Context failures have already been recorded by the client wrapper.
            if not isinstance(error, SummaryContextError):
                monitor.record(type='summary_error', error=type(error).__name__)
            raise
        finally:
            SUMMARY.reset(token)
    compaction._summarize_events_with_trace = summarize
