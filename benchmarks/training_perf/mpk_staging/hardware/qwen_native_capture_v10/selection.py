"""Select a real native request matching compiled Task129 S6/M5 only."""
def select_request(starts,state_indices,accepted,*,actual_tokens,num_spec_decodes):
 if len(starts)!=num_spec_decodes+1 or len(state_indices)<num_spec_decodes or len(accepted)<num_spec_decodes:raise ValueError('Incomplete native speculative metadata')
 if starts[0]!=0 or starts[-1]>actual_tokens or any(b<a for a,b in zip(starts,starts[1:])):raise ValueError('Invalid native token offsets')
 for request in range(num_spec_decodes):
  first,last=starts[request:request+2];slots=state_indices[request]
  if last-first!=5 or len(slots)!=5 or not 1<=accepted[request]<=5 or any(type(s)is not int or s<=0 for s in slots):continue
  unique=list(dict.fromkeys(slots))
  if len(unique)!=5:continue # native-valid duplicates need a different compiled variant
  remap={slot:i+1 for i,slot in enumerate(unique)}
  return {'request':request,'first':first,'last':last,'query_tokens':5,'native_accepted_count':accepted[request],'original_state_slots':slots,'selected_unique_state_slots':unique,'original_source_slot':slots[accepted[request]-1],'compact_state_slots':[remap[s] for s in slots],'compact_source_slot':remap[slots[accepted[request]-1]],'compact_slot_count':6,'reserved_null_slot':0}
 return None
