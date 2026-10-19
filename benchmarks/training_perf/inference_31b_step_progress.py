"""CPU-only dispatch/commit observations; never change a native runner result."""
import json


class StepProgress:
    def __init__(self,path):
        self.path=path
        self.prefill_issued={}
        self.pending={}

    def write(self,event):
        with self.path.open('a') as stream:stream.write(json.dumps(event)+'\n')

    def scheduled(self,output,requests,*,begin_ns,end_ns,step,phase):
        if output.preempted_req_ids:
            self.write(dict(type='invalid',reason='Native preemption',step=step))
        if not output.num_scheduled_tokens:return
        rows=[]
        for request_id,n in output.num_scheduled_tokens.items():
            request=requests[request_id];prompt=request.num_prompt_tokens
            start=self.prefill_issued.get(request_id,0);prefill=min(n,max(0,prompt-start))
            if prefill and prefill!=n:
                self.write(dict(type='invalid',reason='Mixed prefill/decode request',step=step))
            self.prefill_issued[request_id]=start+prefill
            rows.append(dict(request_id=request_id,prompt_tokens=prompt,scheduled_tokens=n,
                prefill_start=start,prefill_tokens=prefill))
        event=dict(type='scheduled',step=step,phase=phase,begin_ns=begin_ns,end_ns=end_ns,requests=rows)
        self.pending[id(output)]=(output,event)
        self.write(event)

    def before_update(self,output,requests):
        if not output.num_scheduled_tokens:return None
        pair=self.pending.pop(id(output),None)
        if pair is None or pair[0] is not output:
            self.write(dict(type='invalid',reason='Native callback has no original dispatch'))
            return None
        event=pair[1];references=[]
        for row in event['requests']:
            request=requests.get(row['request_id'])
            references.append((row,request,len(request.output_token_ids) if request is not None else None))
        return event,references

    def completed(self,context,*,begin_ns,end_ns):
        if context is None:return
        event,references=context;rows=[]
        for scheduled,request,before in references:
            after=len(request.output_token_ids) if request is not None else None
            accepted=list(request.output_token_ids[before:after]) if request is not None else []
            rows.append(dict(request_id=scheduled['request_id'],available=request is not None,
                generated_before=before,generated_after=after,accepted_token_ids=accepted))
        self.write(dict(type='completed',step=event['step'],begin_ns=begin_ns,end_ns=end_ns,requests=rows))
