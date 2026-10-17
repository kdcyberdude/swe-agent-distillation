"""Versioned resident greedy patch against stage4, never edits live/pinned source."""
import difflib,hashlib,json
from pathlib import Path
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source');HERE=Path(__file__).resolve().parent
paths=['include/mirage/persistent_kernel/runtime_header.h','include/mirage/persistent_kernel/persistent_kernel.cuh','src/kernel/runtime.cc','include/mirage/kernel/task_register.h','src/kernel/task_register.cc','src/kernel/graph.cc','python/mirage/mpk/persistent_kernel.py']
old={p:(BASE/p).read_text() for p in paths};new=dict(old)
p=paths[0];s=new[p].replace('  TASK_GEMMA4_KV_OWNER = 127,','  TASK_GEMMA4_KV_OWNER = 127,\n  TASK_GEMMA4_GREEDY_PARTIAL = 130,\n  TASK_GEMMA4_GREEDY_FINAL = 131,')
needle='struct RuntimeConfig {\n';assert s.count(needle)==1
s=s.replace(needle,needle+'''#ifdef MPK_E2B_RESIDENT_GREEDY
  long long *e2b_resident_state,*e2b_current_token,*e2b_position;
  long long *e2b_next_token,*e2b_generated_tokens,*e2b_iteration_trace;
#endif
''');new[p]=s
p=paths[1];s=new[p].replace('using namespace mirage::runtime;','using namespace mirage::runtime;\n#include "tasks/gemma4/gemma4_greedy.cuh"\n#include "tasks/gemma4/resident_control.cuh"',1)
needle='  // meta_tensors[0..6] are always required.';assert s.count(needle)==1
bindings=['e2b_resident_state|resident_state','e2b_current_token|token','e2b_position|position','e2b_next_token|resident_next_token','e2b_generated_tokens|resident_output_tokens','e2b_iteration_trace|resident_iteration_trace']
text='#ifdef MPK_E2B_RESIDENT_GREEDY\n  if(num_workers<1 || num_remote_schedulers!=0 || npes!=1) abort();\n'
# npes is initialized later in original init; singleGPU is checked via Python.
text=text.replace(' || npes!=1','')
for item in bindings:
 field,key=item.split('|');text+=f'  global_runtime_config.{field}=static_cast<long long*>(global_model_tensors.at("{key}"));\n'
text+='#endif\n'
s=s.replace(needle,text+needle)
needle='''#ifdef MODE_ONEPASS
        // prepare_kernel seeds END as the initial start marker.'''
assert s.count(needle)==1
s=s.replace(needle,'''#ifdef MODE_ONEPASS
#ifdef MPK_E2B_RESIDENT_GREEDY
        bool const start_another_graph=gemma4_resident_end(config,iteration_num);
#else
        // prepare_kernel seeds END as the initial start marker.''')
needle='''        bool const start_another_graph = (iteration_num == 0);
        if (!start_another_graph)'''
assert s.count(needle)==1;s=s.replace(needle,'''        bool const start_another_graph = (iteration_num == 0);
#endif
        if (!start_another_graph)''')
needle='''#ifdef MODE_ONEPASS
        // A second BEGIN broadcast is invalid in a single-graph launch.
        if (iteration_num != 0) { __trap(); return; }
#endif'''
assert s.count(needle)==1;s=s.replace(needle,'''#ifdef MODE_ONEPASS
#ifdef MPK_E2B_RESIDENT_GREEDY
        // Every scheduler observes each BEGIN broadcast in queue order.
        if(iteration_num>=511){__trap();return;}
#else
        // A second BEGIN broadcast is invalid in a single-graph launch.
        if (iteration_num != 0) { __trap(); return; }
#endif
#endif''');new[p]=s
# The sole final argmax must own the only END trigger. This avoids assuming
# an acquire edge through an arbitrary multi-leaf release-only counter chain.
p=paths[1];needle='  _init_persistent_kernel(\n      all_fulltasks, all_events, first_tasks, npes, mype, global_model_tensors);';assert new[p].count(needle)==1
check='\n#ifdef MPK_E2B_RESIDENT_GREEDY\n  if(npes!=1 || all_fulltasks.size()!=20424) abort();\n  std::map<int,size_t> resident_counts;\n  for(auto const &task:all_fulltasks) resident_counts[int(task.task_type)]++;\n  std::map<int,size_t> const expected_counts={{0,1},{10,1},{120,18944},{122,521},{123,50},{124,280},{125,355},{127,15},{130,256},{131,1}};\n  if(resident_counts!=expected_counts) abort();\n  size_t end_id=all_events.size(),end_events=0,end_producers=0;\n  for(size_t i=0;i<all_events.size();++i) if(all_events[i].event_type==EVENT_END_OF_TASK_GRAPH) {\n    end_id=i;end_events++;\n    if(all_events[i].num_triggers!=1) abort();\n  }\n  if(end_events!=1) abort();\n  for(auto const &task:all_fulltasks) if(task.trigger_event==end_id) {\n    if(task.task_type!=TASK_GEMMA4_GREEDY_FINAL) abort();\n    end_producers++;\n  }\n  if(end_producers!=1) abort();\n#endif\n'
new[p]=new[p].replace(needle,needle+check)
p=paths[2];needle='''            if (task_type == TASK_ARGMAX_PARTIAL ||''';assert new[p].count(needle)==1;new[p]=new[p].replace(needle,'''            if (task_type == TASK_GEMMA4_GREEDY_PARTIAL ||
                task_type == TASK_ARGMAX_PARTIAL ||''')
p=paths[3];needle='  int register_gemma4_owner_task';at=new[p].index(needle);new[p]=new[p][:at]+'  int register_gemma4_greedy_task(threadblock::Graph const &, std::vector<int> const &);\n'+new[p][at:]
p=paths[4];needle='int TaskRegister::register_argmax_partial_task';at=new[p].index(needle);new[p]=new[p][:at]+(HERE/'register_greedy.inc').read_text()+'\n'+new[p][at:]
p=paths[5];needle='  if (name == "gemma4_kv_store") {';assert new[p].count(needle)==1;new[p]=new[p].replace(needle,'''  if(name=="gemma4_greedy_partial" || name=="gemma4_greedy_final") {
    int variant=task_register->register_gemma4_greedy_task(customized->bgraph,params);
    bool final=name=="gemma4_greedy_final";
    task_config[op]=std::make_tuple(final?2:1,final?1:2,final?TASK_GEMMA4_GREEDY_FINAL:TASK_GEMMA4_GREEDY_PARTIAL,variant);
  } else if (name == "gemma4_kv_store") {''')
p=paths[6];s=new[p];needle='    def gemma4_elementwise_layer(';at=s.index(needle);s=s[:at]+(HERE/'python_greedy.inc').read_text()+'\n'+s[at:]
needle='''    flags = flags + [f"-DMPK_TARGET_CC={target_cc}", "-DMIRAGE_BACKEND_USE_CUDA"]''';assert s.count(needle)==1;s=s.replace(needle,needle+'''\n    if getattr(mpk,"_e2b_resident_greedy",False):
        flags = flags + ["-DMPK_E2B_RESIDENT_GREEDY"]''')
needle='''        assert not self._is_compiled
        
        output_dir = kwargs.get("output_dir", None)''';assert s.count(needle)==1
s=s.replace(needle,'''        assert not self._is_compiled
        resident=kwargs.get("resident_greedy",False)
        if type(resident)is not bool:raise ValueError('explicit resident greedy bool required')
        if resident:
            if self.mode!='onepass' or self.world_size!=1 or self.target_cc not in (89,120) or self.use_nvshmem or self.profiler_tensor is not None or self.spec_decode_config is not None or self.max_num_batched_requests!=1 or self.max_num_batched_tokens!=1 or self.max_seq_length!=32768:
                raise ValueError('resident E2B is original B1 singleGPU greedy32K, no legacy profiler/speculation')
            required={'token':(1,),'position':(1,),'resident_next_token':(1,),'resident_state':(8,),'resident_output_tokens':(512,),'resident_iteration_trace':(512,4)}
            intervals=[]
            for name,shape in required.items():
                t=self._model_tensors.get(name)
                if t is None or tuple(t.shape)!=shape or t.dtype!=torch.int64 or not t.is_contiguous() or t.device.type!='cuda':
                    raise ValueError('actual original resident device control binding required: '+name)
                begin=t.data_ptr();end=begin+t.numel()*t.element_size()
                if any(begin<b and a<end for a,b in intervals):raise ValueError('resident current/next/state/output/trace alias rejected')
                intervals.append((begin,end))
        self._e2b_resident_greedy=resident
        output_dir = kwargs.get("output_dir", None)''')
needle='''    def __call__(self, **kwargs):
        if self.__finalized__:''';assert s.count(needle)==1
s=s.replace(needle,'''    def __call__(self, **kwargs):
        if getattr(self,"_e2b_resident_greedy",False):
            if getattr(self,"_e2b_resident_started",False):raise RuntimeError('resident greedy runtime is single-request; prepare a fresh quiescent runtime')
            self._e2b_resident_started=True
        if self.__finalized__:''')
new[p]=s
extra={'include/mirage/persistent_kernel/tasks/gemma4/gemma4_greedy.cuh':(HERE/'gemma4_greedy.cuh').read_text(),'include/mirage/persistent_kernel/tasks/gemma4/resident_control.cuh':(HERE/'resident_control.cuh').read_text()}
patch=''.join(''.join(difflib.unified_diff(old[p].splitlines(True),new[p].splitlines(True),fromfile='a/'+p,tofile='b/'+p)) for p in paths)
patch+=''.join(''.join(difflib.unified_diff([],text.splitlines(True),fromfile='/dev/null',tofile='b/'+p)) for p,text in extra.items())
(HERE/'resident_greedy.patch').write_text(patch)
for p,text in {**new,**extra}.items():
 dest=HERE/'patched'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(text)
(HERE/'source_pins.json').write_text(json.dumps({p:hashlib.sha256(old[p].encode()).hexdigest() for p in paths},indent=2)+'\n');print(hashlib.sha256(patch.encode()).hexdigest())
