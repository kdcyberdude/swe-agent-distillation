"""Capture generic registered tool declarations without loading any task."""
import json
from pathlib import Path
import tempfile
from swegemma.config import EvalConfig
from swegemma.context import SwegemmaContext
from swegemma.sandbox.subprocess import SubprocessManager
from google.adk.tools.function_tool import FunctionTool
from google.adk.models.lite_llm import _function_declaration_to_tool_param

with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary)
    manager = SubprocessManager(base_dir=base / 'sandboxes')
    config = EvalConfig(tasks_path=base / 'tasks.jsonl', snapshots_dir=base / 'snapshots',
                        results_dir=base / 'results', submission_dir=base,
                        models=None, sandbox='subprocess')
    context = SwegemmaContext(docker_manager=manager, container_id='',
        problem_statement='Generic tool schema fixture.', hints_text='', task=None,
        repo='fixture/project', budget=config.budget, harness=config.harness)
    registry = context.create_tools()
    names = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']
    tools = [_function_declaration_to_tool_param(FunctionTool(registry[name])._get_declaration())
             for name in names]
    Path('/out/adk-tools.json').write_text(json.dumps(tools, indent=2) + '\n')
    print(json.dumps(dict(tools=names, protected_tasks_loaded=0)))
