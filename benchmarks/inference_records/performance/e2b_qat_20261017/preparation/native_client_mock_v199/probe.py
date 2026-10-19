"""Measure first native client initialization against an in-memory HTTP mock."""
import asyncio
import json
from pathlib import Path
import sys
import time
from fork_worker import preload

runtime=preload()
import tiktoken.registry

def state(label):
    return dict(stage=label,CPU_seconds=time.process_time(),threads=len(list(Path('/proc/self/task').iterdir())),
        loaded_encodings=list(tiktoken.registry.ENCODINGS),torch_imported='torch' in sys.modules,
        memory=[s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:','VmHWM:'))])

states=[state('native_preload')];modules=set(sys.modules)
import httpx
from openai import AsyncOpenAI
from google.adk.models.lite_llm import LiteLLMClient

def reply(request):
    return httpx.Response(200,json=dict(id='mock',object='chat.completion',created=0,
        model='gemma-4-e2b-it-qat-w4a16-ct',choices=[dict(index=0,message=dict(role='assistant',content='ok'),finish_reason='stop')],
        usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2)))

async def check():
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as transport:
        client=AsyncOpenAI(api_key='EMPTY',base_url='http://local.invalid/v1',http_client=transport)
        try:
            response=await LiteLLMClient().acompletion(model='openai/gemma-4-e2b-it-qat-w4a16-ct',
                messages=[dict(role='user',content='ok')],tools=None,client=client,temperature=.2,top_p=.95)
            assert response.choices[0].message.content=='ok' and response.usage.total_tokens==2
        finally:await client.close()

asyncio.run(check());states.append(state('after_mock_client'))
print(json.dumps(dict(states=states,new_module_names=sorted(set(sys.modules)-modules),
    scope='No real completion endpoint: httpx.MockTransport returns a fixed CPU response. No data/model mount; no actor or verifier content. This tests memory/thread initialization only.')))
