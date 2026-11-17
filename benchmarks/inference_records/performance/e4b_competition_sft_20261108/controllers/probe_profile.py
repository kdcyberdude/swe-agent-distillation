import hashlib,json
from pathlib import Path
from adk_submission import ModelRegistry,compile_submission,validate_directory
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import build_submission_limits
profile=Path('/repo/benchmarks/official_adk/profiles/e4b-skills/competition-context')
recipe=json.loads(Path('/repo/benchmarks/sft_data/e4b_competition_recipe.json').read_text())
limits,constraints=build_submission_limits()
validate_directory(profile,limits=limits)
models=ModelRegistry();models.register(recipe['model'],LiteLlm(model='openai/task_free_fixture',api_base='http://127.0.0.1:9',api_key='EMPTY'))
def fixture(name):
 def tool()->str:
  raise AssertionError('No tools may execute in this compiler probe')
 tool.__name__=name;tool.__doc__='Task-free schema fixture.';return tool
tools={name:fixture(name) for name in ('run_command','read_file','edit_file','write_file','get_status','submit_patch')}
agent=compile_submission(profile,tool_registry=tools,model_registry=models,limits=limits,generation_constraints=constraints)
cfg=agent.generate_content_config.model_dump(exclude_none=True,mode='json')
assert cfg['max_output_tokens']==16384
assert cfg['thinking_config']['thinking_budget']==16384 and cfg['thinking_config']['include_thoughts'] is True
extra=agent.model._additional_args['extra_body']
assert extra['thinking_token_budget']==16384 and extra['chat_template_kwargs']['enable_thinking'] is True
assert agent.model.__dict__['_adk_include_thoughts'] is True
assert '{problem_description}' in agent.instruction and '{hints?}' in agent.instruction
result=dict(status='passed',generation_config=cfg,model_extra_body=extra,include_thoughts=True,
 persistent_task_interpolation=True,tools_executed=0,model_calls=0,
 profile_sha256=hashlib.sha256((profile/'agent.yaml').read_bytes()).hexdigest(),
 limitation='Task-free fixtures test compiler/config wiring, not tool implementations, serving or task quality.')
Path('/work/profile-compiler-probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
