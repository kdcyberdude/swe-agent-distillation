"""Compile a submission dir with the official compiler, dummy tools and a stand-in model (no inference)."""
import sys
from adk_submission import compile_submission
from adk_submission.registry import ModelRegistry
from google.adk.models.lite_llm import LiteLlm

def make(name):
    def tool(**kw):
        return '{}'
    tool.__name__ = name
    tool.__doc__ = name
    return tool

names = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']
tools = {n: make(n) for n in names}
models = ModelRegistry()
models.register('Inkling-2-Mini', LiteLlm(model='openai/Inkling-2-Mini', api_base='http://127.0.0.1:1/v1'))
agent = compile_submission(submission_dir=sys.argv[1], tool_registry=tools, model_registry=models)
def walk(a, d=0):
    print('  ' * d + type(a).__name__, a.name, [getattr(t, 'name', type(t).__name__) for t in getattr(a, 'tools', [])])
    for s in getattr(a, 'sub_agents', []):
        walk(s, d + 1)
walk(agent)
