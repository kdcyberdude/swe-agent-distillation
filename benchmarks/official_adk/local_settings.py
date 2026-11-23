"""Options for ADK-only, time-budgeted competition experiments."""

import argparse
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HARNESSES = ("adk",)
AGENT_PROFILES = ("pi", "starter", "mini-swe", "custom")
COMPETITION_MODELS = tuple(f'gemma-4-{size}-it-qat-w4a16-ct' for size in ('31b', '12b', 'e4b', 'e2b'))
DEFAULTS = dict(
    harness="adk", agent_profile="pi", model="gemma-4-31b-it-qat-w4a16-ct", model_dir=None,
    submission_dir=None, minutes=60.0, task_minutes=60.0, context_length=32768,
    compaction_tokens=None, compaction_interval=15, compaction_overlap=2,
    compaction_retain_events=5, no_compaction=False, competition_settings=True,
    adaptive_compaction=False, compaction_state_dir=None,
    max_output_tokens=None, thinking_budget=None, temperature=None, top_p=None, seed=None,
    max_tool_calls=200, max_turns=800, command_timeout=300, verification_timeout=300,
    tensor_parallel=2, pipeline_parallel=3, data_parallel=1, gpu_memory_utilization=0.90,
    port=8000, cpu_threads=16, memory_gib=64,
    startup_timeout=1200, tool_call_parser=None, reasoning_parser=None,
)


def add_options(parser, defaults=None):
    defaults = DEFAULTS | (defaults or {})
    parser.add_argument("--harness", choices=HARNESSES)
    parser.add_argument("--agent-profile", choices=AGENT_PROFILES,
                        help="ADK agent configuration: pi-style agent (default), starter, Mini-SWE-inspired Bash agent, or custom YAML")
    parser.add_argument("--model")
    for key in ("model-dir", "submission-dir", "tool-call-parser", "reasoning-parser", "compaction-state-dir"):
        parser.add_argument(f"--{key}")
    parser.add_argument("--minutes", type=float, help="Whole benchmark minutes, starting after server readiness (default: 60)")
    parser.add_argument("--task-minutes", type=float, help="Maximum wall minutes for one task, including setup and grading (default: 60)")
    parser.add_argument("--context-length", "--context", type=int, dest="context_length")
    parser.add_argument("--compaction-tokens", "--compaction-length", type=int, dest="compaction_tokens",
                        help="Local trigger: 24576 at32K, 80%% of larger contexts; organizer:14336")
    for key in ("compaction-interval", "compaction-overlap", "compaction-retain-events",
                "max-output-tokens", "thinking-budget", "max-tool-calls", "max-turns", "command-timeout",
                "verification-timeout", "tensor-parallel", "pipeline-parallel", "data-parallel", "port",
                "cpu-threads", "memory-gib", "startup-timeout", "seed"):
        parser.add_argument(f"--{key}", type=int)
    for key in ("temperature", "top-p", "gpu-memory-utilization"):
        parser.add_argument(f"--{key}", type=float)
    parser.add_argument("--no-compaction", action="store_true")
    parser.add_argument('--adaptive-compaction', action='store_true',
                        help='Monitor summary context and persist1000-token threshold backoffs')
    parser.add_argument("--competition-settings", action=argparse.BooleanOptionalAction,
                        help="Use organizer context/compaction settings and disable the local output-budget guard (default)")
    parser.set_defaults(**defaults)


def validate(options):
    c = DEFAULTS | options
    if c["harness"] not in HARNESSES:
        raise ValueError("Competition experiments run inside ADK; select --agent-profile instead")
    if c['agent_profile'] not in AGENT_PROFILES:
        raise ValueError('Unknown ADK agent profile')
    if c['agent_profile'] == 'custom' and not c['submission_dir']:
        raise ValueError('The custom ADK profile requires --submission-dir')
    for key in ("minutes", "task_minutes", "context_length", "command_timeout", "verification_timeout",
                "tensor_parallel", "pipeline_parallel", "data_parallel", "cpu_threads", "memory_gib", "startup_timeout"):
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if c["tensor_parallel"] * c["pipeline_parallel"] * c['data_parallel'] != 6:
        raise ValueError("tensor_parallel × pipeline_parallel × data_parallel must use exactly GPUs 0–5")
    if not 0 < c["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    for key in ("port",):
        if not 1 <= c[key] <= 65535:
            raise ValueError(f"Invalid {key}")
    for key in ("max_tool_calls", "max_turns", "max_output_tokens"):
        if c[key] is not None and c[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if c["temperature"] is not None and (not math.isfinite(c["temperature"]) or c["temperature"] < 0):
        raise ValueError("temperature must be finite and nonnegative")
    if c["top_p"] is not None and not 0 < c["top_p"] <= 1:
        raise ValueError("top_p must be between 0 and 1")
    if c["thinking_budget"] is not None and not 0 <= c["thinking_budget"] <= 32768:
        raise ValueError("thinking_budget must be in 0..32768")
    if c["max_output_tokens"] is not None and c["max_output_tokens"] > 32768:
        raise ValueError("Official ADK generation constraints cap output at 32768 tokens")
    if c["max_output_tokens"] is not None and c["max_output_tokens"] > c["context_length"]:
        raise ValueError("max-output-tokens cannot exceed context-length")
    if c['competition_settings']:
        if c['adaptive_compaction']:
            raise ValueError('Adaptive compaction requires local host settings')
        if c['model'] not in COMPETITION_MODELS:
            raise ValueError('--competition-settings requires a permitted Gemma 4 QAT model')
        expected = dict(context_length=32768, compaction_interval=15, compaction_overlap=2,
                        compaction_retain_events=5, no_compaction=False)
        if any(c[key] != value for key, value in expected.items()) or c['compaction_tokens'] not in (None, 14336):
            raise ValueError('--competition-settings requires the organizer context/compaction settings')
    if c["compaction_tokens"] is None:
        c["compaction_tokens"] = (24000 if c['adaptive_compaction'] else 14336 if c['competition_settings'] else
                                  c['context_length'] * 4 // 5 if c['context_length'] > 32768 else 24576)
    if c['adaptive_compaction'] and (c['no_compaction'] or c['compaction_tokens'] < 1000):
        raise ValueError('Adaptive compaction requires an enabled threshold of at least1000 tokens')
    if not c['no_compaction'] and c["compaction_tokens"] is not None and not 0 < c["compaction_tokens"] < c["context_length"]:
        raise ValueError("compaction-tokens must be positive and below context-length")
    if c["compaction_interval"] < 1 or not 0 <= c["compaction_overlap"] < c["compaction_interval"] or c["compaction_retain_events"] < 1:
        raise ValueError("ADK needs positive interval/retention and 0 <= overlap < interval")
    return c
