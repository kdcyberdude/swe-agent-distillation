"""Exercise the actual vLLM CLI dispatch without creating an engine or CUDA context."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import vllm.entrypoints.cli.main as cli
import vllm.entrypoints.cli.serve as serve
from vllm.platforms import current_platform

config = json.loads(Path(sys.argv[1]).read_text())
assert config['native_vllm_cli']
old = json.loads(Path(sys.argv[2]).read_text())['server_command']
arguments = old[3:] + ['--api-server-count', '6']
captured = []
with patch.object(serve, 'run_multi_api_server', side_effect=lambda args: captured.append(args)), \
        patch.object(current_platform, 'device_type', 'cuda'), \
        patch.object(sys, 'argv', ['vllm', 'serve', *arguments]):
    cli.main()
assert len(captured) == 1
args = captured[0]
assert args.api_server_count == args.data_parallel_size == 6
assert args.max_num_seqs == 128 and args.max_num_batched_tokens == 8192
assert args.max_model_len == 32768 and args.dtype == 'bfloat16' and args.seed == 42
assert args.scheduler_cls == 'inference_adk_qat_scheduler.ObservedScheduler'
assert args.reasoning_parser == args.tool_call_parser == 'gemma4'
assert args.async_scheduling and not args.scheduler_reserve_full_isl
import torch
assert not torch.cuda.is_initialized()
base = Path(importlib.util.find_spec('vllm').origin).parent
sources = {name: (base / name).read_text() for name in
    ['entrypoints/openai/api_server.py', 'entrypoints/launchers/api_server/entry.py',
     'entrypoints/cli/serve.py', 'entrypoints/cli/main.py']}
Path(sys.argv[3]).write_text(json.dumps(dict(api_servers=args.api_server_count,
    data_parallel=args.data_parallel_size, max_num_seqs=args.max_num_seqs,
    max_num_batched_tokens=args.max_num_batched_tokens, cuda_initialized=False,
    engine_constructed=False, parser_device_type_mocked=True, sources=sources), indent=2) + '\n')
print('Native six-API CLI dispatch preserves QAT/32K/batch/scheduler/parser flags; no engine or CUDA initialization.')
