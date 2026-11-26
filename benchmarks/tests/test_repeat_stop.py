"""The training-only repeated-call stop ends an episode through the harness budget (no organizer libraries)."""
import asyncio
from dataclasses import dataclass
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1] / 'official_adk'
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('official_runtime_repeat', HERE / 'runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


@dataclass(frozen=True)
class Budget:
    tool_calls: int | None = 30


class Context:
    def __init__(self):
        self.budget, self.tool_calls_used = Budget(), 0

    def create_tools(self):
        def run_command(command: str) -> str:
            """Run a shell command."""
            self.tool_calls_used += 1
            return 'ok'

        async def read_file(path: str) -> str:
            self.tool_calls_used += 1
            return 'text'
        return dict(run_command=run_command, read_file=read_file)


def test_third_identical_call_in_a_row_exhausts_the_budget_and_keeps_tool_signatures(tmp_path):
    runtime.install_repeat_stop(Context, tmp_path, 3)
    context = Context()
    tools = context.create_tools()
    assert str(inspect.signature(tools['run_command'])) == '(command: str) -> str'
    assert tools['run_command'].__doc__ == 'Run a shell command.'
    assert inspect.iscoroutinefunction(tools['read_file'])
    tools['run_command'](command='ls')
    tools['run_command'](command='ls')
    asyncio.run(tools['read_file'](path='a'))  # A different call resets the count.
    tools['run_command'](command='ls')
    tools['run_command'](command='ls')
    assert context.budget.tool_calls == 30 and not (tmp_path / 'repeat_stop.json').exists()
    assert tools['run_command'](command='ls') == 'ok'
    assert context.budget.tool_calls == context.tool_calls_used == 6
    assert json.loads((tmp_path / 'repeat_stop.json').read_text()) == dict(tool='run_command', repeats=3, tool_calls=6)
