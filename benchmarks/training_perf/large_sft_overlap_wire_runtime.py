"""Individual-request transport for the compiled six-stage receive-ahead plan.

Input slots are borrowed through the compute callback's queued CUDA reads.
NCCL receives follow those current-stream reads before overwriting a reused
slot. Output overwrite waits for its previous send. Keep buffers alive through
the caller's final CUDA synchronization; CPU completion alone is insufficient.
"""


class Runtime:
    def __init__(self,torch,dist,compiled,stage):
        assert stage in range(6) and dist.get_world_size()==6
        rank=compiled['gpus'][stage]
        assert dist.get_rank()==rank and torch.cuda.current_device()==rank
        self.torch,self.dist,self.compiled,self.stage=torch,dist,compiled,stage
        self.device=torch.device('cuda',rank);self.program=compiled['programs'][stage]
        shape=(1,1024,5376)
        self.input_buffers=[torch.empty(shape,device=self.device,dtype=torch.bfloat16)
            for _ in range(compiled['input_slots'][stage])]
        self.output_buffers=[torch.empty(shape,device=self.device,dtype=torch.bfloat16)
            for _ in range(compiled['output_slots'][stage])]
        self.inputs={};self.ready_outputs={};self.pending_sends={}
        self.passes=self.sends=self.receives=self.computes=self.send_reuses=self.pending_send_reuses=0

    def message(self,row,kind):
        wire=self.compiled['messages'][row['message']]
        source,destination=wire['source'],wire['destination']
        assert self.stage==(source if kind=='send' else destination)
        peer=destination if kind=='send' else source
        assert row['peer_stage']==peer and row['peer']==self.compiled['gpus'][peer]
        assert (row['start'],row['end'])==(wire['start'],wire['end'])
        return wire

    def execute(self,compute):
        assert not self.inputs and not self.ready_outputs and not self.pending_sends
        torch,dist=self.torch,self.dist
        for row in self.program:
            kind=row['kind']
            if kind=='recv':
                self.message(row,kind);slot=row['slot'];assert slot not in self.inputs
                value=self.input_buffers[slot][:,:row['end']-row['start']]
                # ProcessGroupNCCL synchronizes its stream with the caller's
                # current stream, including the old consumer of this slot.
                work=dist.irecv(value,src=row['peer'])
                self.inputs[slot]=(row['message'],value,work);self.receives+=1
            elif kind=='send':
                wire=self.message(row,kind);slot=row['slot']
                assert self.ready_outputs.pop(slot)==wire['producer'] and slot not in self.pending_sends
                value=self.output_buffers[slot][:,:row['end']-row['start']]
                self.pending_sends[slot]=dist.isend(value,dst=row['peer']);self.sends+=1
            else:
                assert kind=='compute';incoming=None
                if row['input_slot'] is not None:
                    message,incoming,work=self.inputs.pop(row['input_slot'])
                    assert message==row['input_message'];work.wait()
                outgoing=compute(row,incoming);slot=row['output_slot']
                if slot is not None:
                    assert slot not in self.ready_outputs
                    if slot in self.pending_sends:
                        work=self.pending_sends.pop(slot);self.send_reuses+=1
                        self.pending_send_reuses+=not work.is_completed();work.wait()
                    assert outgoing.shape==(1,row['end']-row['start'],5376)
                    assert outgoing.dtype==torch.bfloat16 and outgoing.device==self.device
                    self.output_buffers[slot][:,:row['end']-row['start']].copy_(outgoing)
                    self.ready_outputs[slot]=row['task']
                else:assert outgoing is None
                del incoming,outgoing
                self.computes+=1
        assert not self.inputs and not self.ready_outputs
        for work in self.pending_sends.values():work.wait()
        self.pending_sends.clear();self.passes+=1
        return dict(passes=self.passes,sends=self.sends,receives=self.receives,computes=self.computes,
            output_slot_reuses=self.send_reuses,pending_send_reuses=self.pending_send_reuses,
            input_slots=len(self.input_buffers),output_slots=len(self.output_buffers),
            fixed_buffer_bytes=sum(value.numel()*value.element_size() for value in self.input_buffers+self.output_buffers),
            all_logical_owners_closed=True,all_requests_joined_to_current_stream=True)
