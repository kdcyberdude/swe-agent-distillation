"""Bounded actor-request validation; deliberately abort streams, execute no tools."""
import asyncio,gzip,json,time
from pathlib import Path
import httpx
async def run(work,recipe):
 rows=[]
 for split in ('train','validation'):
  for receipt in (work/'screen'/split).glob('*.json'):
   if json.loads(receipt.read_text())['status']!='complete':continue
   with gzip.open(receipt.with_suffix('.jsonl.gz'),'rt') as stream:
    for line in stream:
     row=json.loads(line)
     if row['kind']=='action':rows.append(row)
 if not rows:return dict(status='no_completed_actions',requests=0)
 ordered=sorted(rows,key=lambda r:r['loss_start'])
 selected=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
 log=work/'actor-request-probes.jsonl'
 results=[]
 async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=60,trust_env=False) as client:
  for row in selected:
   messages=json.loads(json.dumps(row['messages']))
   for message in messages:
    for call in message.get('tool_calls') or []:
     if isinstance(call['function']['arguments'],dict):
      call['function']['arguments']=json.dumps(call['function']['arguments'],ensure_ascii=False)
   request=dict(model=recipe['model'],messages=messages,tools=row['tools'],stream=True,
    temperature=recipe['actor_generation']['temperature'],top_p=recipe['actor_generation']['top_p'],
    max_completion_tokens=recipe['actor_generation']['max_output_tokens'],
    thinking_token_budget=recipe['actor_generation']['thinking_config']['thinking_budget'],
    chat_template_kwargs=dict(enable_thinking=True))
   began=time.monotonic()
   record=dict(input_tokens=row['loss_start'],summary_number=row['summary_number'],request=request,
    source=row['source'],tools_executed=0,accuracy_claim=False)
   try:
    async with client.stream('POST','/v1/chat/completions',json=request) as response:
     record['http_status']=response.status_code
     if response.status_code==200:
      async for line in response.aiter_lines():
       if line:
        record['first_chunk']=line;break
      record['policy']='stream deliberately aborted after first chunk; request-validation evidence only'
     else:record['error_body']=(await response.aread()).decode(errors='replace')
   except Exception as e:record['error']=type(e).__name__+': '+str(e)
   record['elapsed_seconds']=time.monotonic()-began
   with log.open('a') as stream:stream.write(json.dumps(record,ensure_ascii=False)+'\n')
   results.append({k:v for k,v in record.items() if k not in ('request','source','first_chunk','error_body')})
 return dict(status='review_required',requests=len(results),results=results)
