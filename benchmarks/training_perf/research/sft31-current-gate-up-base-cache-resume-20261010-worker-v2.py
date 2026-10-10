"""Default-off original-six cache learner; immutable candidate/Ready V4 composition."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

_cache_here=Path(__file__).resolve().parent
_cache_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_cache_new='sft31-current-gate-up-base-cache-resume-20261010-'
_ready_path=_cache_here/(_cache_old+'worker-v4.py')
if hashlib.sha256(_ready_path.read_bytes()).hexdigest()!='bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645':
    raise ValueError('Frozen complete Ready V4 provider')
_spec=importlib.util.spec_from_file_location('cache_exact_complete_Ready_V4',_ready_path)
_ready=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_ready)
validate_mount_transition=_ready.validate_mount_transition
_mount_refs,_mount_pinned=_ready._mount_refs,_ready._mount_pinned
_cache_binding_path=_cache_here/(_cache_new+'binding-v2.py')
if hashlib.sha256(_cache_binding_path.read_bytes()).hexdigest()!='090740647121081ea42918d317423d9bc335a8a4f5227fbdc43af6457b526bcb':
    raise ValueError('Frozen repaired cache component binding')
_spec=importlib.util.spec_from_file_location('cache_exact_component_binding',_cache_binding_path)
_cache_binding=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_cache_binding)
_cache_refs={
 'V1_component_source_proof':dict(path=str(_cache_here/(_cache_new+'proof-v1.json')),bytes=18485,sha256='5055a61a7cb70079de92e0ecba4fe69b69a3678662776210c1b83f09ec8511df'),
 'V2_ready_component_source_proof':dict(path=str(_cache_here/(_cache_new+'proof-v2.json')),bytes=37879,sha256='1a734a7a2bf7da3b4528ded313bfd5a4053a160367615ee278173d82d2aa5f3f'),
 'V2_component_independent_review':dict(path=str(_cache_here/(_cache_new+'independent-cache-review-v2.json')),bytes=21712,sha256='22050e8148aecdc84868fa3607adb3007e66b5b7a746dc3dc27b2df9429d6a12'),
 'Ready_V4_source_proof':dict(path=str(_cache_here/(_cache_old+'proof-v4.json')),bytes=22010,sha256='e555c3fc5ffb8ecef8ae3d338ccea6b11f042c62a4e80394dd89085c7f23e05c'),
 'Ready_V4_independent_review':dict(path=str(_cache_here/(_cache_old+'independent-review-v4.json')),bytes=26400,sha256='a1aa7e494abfe29826bfcd2fb3f7e115468ebc1649e5d79085bbfe2dde080f80')}
_CACHE_NEW_FIELDS={'gate_up_base_cache','gate_up_cache_prerequisites','expected_cache_counts'}


def cache_counts(updates):
    require(type(updates) is int and 1<=updates<=6,'Only original-six bounded cache learner')
    passes=updates+1
    return dict(layers=60,roles=['gate_proj','up_proj'],chunks_per_layer=2,
        misses=240*passes,hits=240*passes,actual_equal_checks=480*passes,
        cached_grouped_pairs=120*passes,native_logical_slices_avoided=240*passes,
        full_group_GEMMs=120*passes,sibling_hits=120*passes,
        private_VJPs=700*passes,max_retained_bytes_per_rank=11333468160)


def validate_cache_transition(plan,earned=None,review=None):
    require(plan['sustained_runtime']['mode']=='integration','Cache learner original-six only')
    require(plan['gate_up_cache_prerequisites']==_cache_refs,'Exact reviewed cache source prerequisites')
    records={key:_mount_pinned(value) for key,value in _cache_refs.items()}
    require(all(records[key]['passed'] for key in ('V1_component_source_proof','V2_ready_component_source_proof','Ready_V4_source_proof'))
        and all(records[key]['source_review_passed'] for key in ('V2_component_independent_review','Ready_V4_independent_review')),
        'Frozen component and complete Ready V4 source reviews pass')
    path=HERE/(_cache_old+'prepare-integration-v4.json')
    require(sha(path)=='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320','Protected original Ready V4 workload')
    prior=read(path);flags=dict(root_admitted=not plan['default_off'],source_review_passed=not plan['default_off'])
    require(plan['gate_up_base_cache']==dict(**flags,layers=list(range(60)),roles=['gate_proj','up_proj'],
        cap_bytes_per_rank=11333468160,represented_input_equality=True,
        original_native_input_VJP=True,grouped_cached_pair_witness=True),
        'Only exact reviewed cache binding/cap; no arbitrary memory or arithmetic switch')
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256',
        'root_binding','held_commands','future_queue_schema','declared_earned_field_changes',
        'default_off','dispatch_allowed','hold_reason','root_source_admission',
        'layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch'}|_CACHE_NEW_FIELDS
    require(set(plan)<=set(prior)|_CACHE_NEW_FIELDS|{'root_source_admission'}
        and all(plan[key]==value for key,value in prior.items() if key not in allowed),
        'Every other original math/corpus/objective/checkpoint/raw-cap/optimizer/budget field exact')
    require(set(plan['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|_CACHE_NEW_FIELDS
        and plan['expected_cache_counts']==cache_counts(6),'Explicit cache earned fields and exact six-update cache counts')
    require(all(plan[key]==(prior[key] if plan['default_off'] else {**prior[key],**flags}) for key in
        ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch')),
        'All existing binding dictionaries change only original root opt-in flags')
    if earned is not None:
        require(all(plan[key]==earned[key] for key in ('layer_sharded_binding','inner_mlp_replay','two_buffer_prefetch','raw_resident')),
            'Original admitted P2/MLP/raw storage contract unchanged')
    if review is not None:
        require(review['gate_up_cache_prerequisites']==_cache_refs,'Root source review binds exact cache prerequisites')


def grouped_sources():
    """Whole-source inverses; native zero-call completion requires two witnessed hits."""
    helper=HERE/'sft31-current-grouped-training-binding-resume-20261009-helper-v1.py'
    reuse=HERE/'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py'
    helper_source=helper.read_text();reuse_source=reuse.read_text()
    require(sha(helper)=='f416b1597c3cf69216bc295ddbcfd32d86597c4677283186025344d10dbab168'
        and sha(reuse)=='7745782c6be65e5cb2e6dd675f234ad9576f247cf7c387dbe47d2ea3e7085b65','Original grouped binding source pins')
    end_before="            require(state['calls']==2,'Exactly two original sibling slices per complete lifecycle')"
    end_after="""            if cache_pair is None:
                require(state['calls']==2,'Exactly two original sibling slices per complete lifecycle')
            else:
                cache,cycle,chunk,hits,equals=cache_pair
                require(state['calls']==0 and cache.phase=='backward' and not cache.blocked_on_failed_join
                    and cache.cycle==cycle and cache.active_chunk==chunk
                    and cycle[0]==cache.owner.generation and chunk[0]==cache.owner.current_layer
                    and cache.hits==hits+2 and cache.equal_checks==equals+2,
                    'Exactly two same current backward-chunk cache hits/equality witnesses before zero-native-call completion')
                stats['cached_pairs']+=1
                stats['cached_equal_checks']+=2
                stats['native_logical_slices_avoided']+=2"""
    changed_reuse=seams.change(reuse_source,(
        ("    def end(interrupted=False):","    def end(interrupted=False,cache_pair=None):"),
        (end_before,end_after),
        ("        if interrupted:\n            stats['interrupted_lifecycles']+=1",
         "        if interrupted:\n            if cache_pair is not None:\n                cache,cycle,chunk,hits,equals=cache_pair\n                if cache.hits==hits+2:\n                    require(state['calls']==0 and cache.phase=='backward' and not cache.blocked_on_failed_join\n                        and cache.cycle==cycle and cache.active_chunk==chunk\n                        and cycle[0]==cache.owner.generation and chunk[0]==cache.owner.current_layer\n                        and cache.equal_checks==equals+2,'Interrupted cached pair retains exact two witnesses')\n                    stats['cached_pairs']+=1\n                    stats['cached_equal_checks']+=2\n                    stats['native_logical_slices_avoided']+=2\n            stats['interrupted_lifecycles']+=1"),
        ("        interrupted_lifecycles=0,completed_lifecycles=0,interrupted_call_counts={},new_VJP_arithmetic=False)",
         "        interrupted_lifecycles=0,completed_lifecycles=0,interrupted_call_counts={},new_VJP_arithmetic=False,\n        cached_pairs=0,cached_equal_checks=0,native_logical_slices_avoided=0)")))
    changed_helper=seams.change(helper_source,(
        ("    path=HERE/(PREFIX+'reuse-helper-v1.py');spec=importlib.util.spec_from_file_location('private_training_sibling_lifetime',path)\n    reuse=importlib.util.module_from_spec(spec);spec.loader.exec_module(reuse)",
         '    reuse=_cache_grouped_reuse'),
        ('            begin(group,inputs)',
         "            cache=getattr(module,'_gate_up_base_cache',None)\n            require(cache is not None and cache.active_chunk is not None,'Installed cache chunk before grouped tile')\n            cache_pair=(cache,cache.cycle,cache.active_chunk,cache.hits,cache.equal_checks) if cache.phase=='backward' else None\n            begin(group,inputs)"),
        ('                end(interrupted=True)','                end(interrupted=True,cache_pair=cache_pair)'),
        ('            else:end()','            else:end(cache_pair=cache_pair)')))
    return helper,reuse,changed_helper,changed_reuse


def _cache_build_route(plan,output):
    route=_cache_binding.build_route(plan,output)
    helper,reuse,helper_source,reuse_source=grouped_sources()
    reuse_module=compile_module(reuse_source,reuse,'private_cache_grouped_pair_witness')
    helper_module=compile_module(helper_source,helper,'private_cache_grouped_MLP_lifecycle',{'_cache_grouped_reuse':reuse_module})
    gpu=route.route.worker.base
    namespace=gpu._original_raw_route_context.__wrapped__.__globals__
    original_load=namespace['load']
    require(Path(namespace['BINDING'])==helper,'Actual selected grouped helper path')
    def private_load(path,name):
        return helper_module if Path(path)==helper else original_load(path,name)
    namespace['load']=private_load
    route.namespace.update(admission=admission,AP=AP,PREP=PREP)
    route.run=FunctionType(route.route.run.__code__,route.namespace,'run')
    route.grouped_cache_helper,route.grouped_cache_reuse=helper_module,reuse_module
    return route


_build_node=next(node for node in ast.parse(_ready._ready_source).body if isinstance(node,ast.FunctionDef) and node.name=='build_route')
_build_source=''.join(_ready._ready_source.splitlines(keepends=True)[_build_node.lineno-1:_build_node.end_lineno])
_cache_source=_ready.seams.change(_ready._ready_source,(
    ("PREFIX = '"+_cache_old+"'","PREFIX = '"+_cache_new+"'"),
    ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v2.json'"),
    ("f'admitted-{mode}-v4.json'","f'admitted-{mode}-v2.json'"),
    ("PREFIX + 'controller-v4.py'","PREFIX + 'controller-v2.py'"),
    ("for mode in ('integration', 'sustained')","for mode in ('integration',)"),
    ("'checkpoint_identity', 'checkpoint_mount_prerequisites'))","'checkpoint_identity', 'checkpoint_mount_prerequisites', 'gate_up_base_cache', 'gate_up_cache_prerequisites', 'expected_cache_counts'))"),
    (_build_source,'build_route=_cache_build_route\n'),
    ("'centered_attention', 'fused_attention', 'two_buffer_prefetch'}","'centered_attention', 'fused_attention', 'two_buffer_prefetch', 'gate_up_base_cache'}"),
    ('"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\'):"',
     '"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\', \'gate_up_base_cache\'):"'),
    ("    refs = plan['combined_actual_prerequisites']","    validate_cache_transition(plan,earned,review)\n    refs = plan['combined_actual_prerequisites']")))
exec(compile(_cache_source,__file__+':whole_Ready_V4_cache_learner_inverse','exec'),globals())
