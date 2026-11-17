import sys,json,asyncio,inspect
from pathlib import Path
sys.path.insert(0,'/repo/benchmarks/official_adk')
import runtime
from local_settings import DEFAULTS
from adk_submission import compile_submission
from swegemma.config import build_submission_limits
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models.lite_llm import LiteLLMClient
from google.adk.events import Event
from google.genai import types
import litellm
runtime.SUBMISSION=Path('/submission')
c=DEFAULTS|dict(model='gemma-4-e4b-it-qat-w4a16-ct',context_length=32768,tensor_parallel=1,pipeline_parallel=1)
server,adapters=runtime.server_objects(c)
server.config.host='127.0.0.1'
models=server.create_model_registry(aliases={c['model']:c['model']},model_prefix='openai/',api_key='EMPTY')
def stub(name):
 def tool()->str:
  """CPU compile fixture; never execute."""
  raise AssertionError('must not execute')
 tool.__name__=name
 return tool
registry={name:stub(name) for name in ('run_command','read_file','edit_file','write_file','get_status','submit_patch')}
limits,constraints=build_submission_limits()
agent=compile_submission(runtime.SUBMISSION,registry,models,limits=limits,generation_constraints=constraints,adapter_manifest=adapters)
report=dict(model=agent.model.model,canonical_model=agent.canonical_model.model,output=agent.generate_content_config.max_output_tokens,adapters=list(adapters.adapters))
assert 'distilled' in agent.canonical_model.model
async def fake(self,model,messages,tools=None,**kwargs):
 report['summary_http']=dict(model=model,messages=messages,tools=tools,parameters={k:v for k,v in kwargs.items() if k not in ('api_key',)})
 return litellm.ModelResponse(model=model,choices=[dict(message=dict(role='assistant',content='Fixture summary.'),finish_reason='stop')],usage=dict(prompt_tokens=100,completion_tokens=3,total_tokens=103))
LiteLLMClient.acompletion=fake
summarizer=LlmEventSummarizer(llm=agent.canonical_model)
event=Event(author='user',content=types.Content(role='user',parts=[types.Part(text='Repair fixture.')]))
result=asyncio.run(summarizer.maybe_summarize_events(events=[event]))
assert result.actions.compaction.compacted_content.parts[0].text=='Fixture summary.'
print(json.dumps(report,default=str))
import google.adk.runners
source=inspect.getsource(google.adk.runners.Runner)
for i,line in enumerate(source.splitlines()):
 if 'LlmEventSummarizer' in line:print('\n'.join(source.splitlines()[max(0,i-8):i+8]))
