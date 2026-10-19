"""Omit Gemma4 proposals whose entire singleton prompt chunk is unfinished."""
from functools import wraps


class PartialPrefillDrafts:
    def __init__(self,native):
        self.native=native
        self.skipped_calls=0
        self.skipped_prompt_tokens=0
        self.delegated_calls=0
        self.discarded_chunks=[]

    def discardable(self,speculator,batch,args,kwargs):
        # Optional positional arguments include dummy/profile flags. Delegate
        # those calls rather than interpreting a different calling convention.
        if (len(args)>10 or kwargs.get('dummy_run',False) or kwargs.get('is_profile',False)
                or kwargs.get('skip_attn_for_dummy_run',False)
                or kwargs.get('dp_sync') is not None or kwargs.get('mm_inputs') is not None
                or speculator.dp_size!=1 or speculator.pcp_manager is not None
                or speculator.supports_mm_inputs or speculator.advance_draft_positions
                or speculator.num_speculative_steps!=4
                or batch.num_reqs!=1 or not batch.has_prefill or batch.num_draft_tokens!=0
                or batch.has_structured_output_reqs):
            return False
        computed=int(batch.num_computed_prefill_tokens_np[0])
        scheduled=int(batch.num_scheduled_tokens[0])
        prompt=int(batch.prefill_len_np[0])
        return bool(batch.is_prefilling_np[0] and 0<=computed and 0<scheduled<=1024
            and computed+scheduled<prompt)

    def propose(self,speculator,batch,*args,**kwargs):
        if self.discardable(speculator,batch,args,kwargs):
            self.skipped_calls+=1
            self.skipped_prompt_tokens+=int(batch.num_scheduled_tokens[0])
            self.discarded_chunks.append(dict(request_id=batch.req_ids[0],
                computed_prefill_tokens=int(batch.num_computed_prefill_tokens_np[0]),
                scheduled_tokens=int(batch.num_scheduled_tokens[0]),prompt_tokens=int(batch.prefill_len_np[0])))
            # The target sampler still supplies native num_sampled=0 and all
            # original postprocessing/three-message feedback still runs. These
            # placeholders cannot be scheduled as drafts for an unfinished
            # prompt. The final prompt chunk delegates the complete native
            # proposal, rebuilding every input and all four used drafts.
            return speculator.draft_tokens[:batch.num_reqs].zero_()
        self.delegated_calls+=1
        return self.native(speculator,batch,*args,**kwargs)


def wrapped(policy):
    @wraps(policy.native)
    def propose(speculator,input_batch,*args,**kwargs):
        return policy.propose(speculator,input_batch,*args,**kwargs)
    return propose
