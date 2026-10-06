"""Fresh FAST2 namespace sidecar; original workerV2/source packet remain unchanged."""
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v2 as __namespace_parent_source_v3

globals().update({name:value for name,value in vars(__namespace_parent_source_v3).items() if not name.startswith('__')})
for _name,_value in vars(__namespace_parent_source_v3).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__namespace_parent_source_v3):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound

# This source map and the worker's restore packet/review are the original699.
source_pins=__namespace_parent_source_v3.source_pins
NAMESPACE_PACKET=G/'reports/native_CURRENT_FAST2_namespace_successors_v1_CPU_readiness.json'
NAMESPACE_REVIEW=G/'reports/native_CURRENT_FAST2_namespace_successors_v1_independent_source_review.json'
_namespace_evidence=None
_old_validate_manifest=validate_manifest_without_writing
_code=build.__code__
c.require(_code.co_consts.count('RESUMNATIVEK6RESTOREV6CURRENTFAST1')==1,'Exactly one original fresh candidate namespace required')
_code=_code.replace(co_consts=tuple('RESUMNATIVEK6RESTOREV6CURRENTFAST2' if value=='RESUMNATIVEK6RESTOREV6CURRENTFAST1' else value
    for value in _code.co_consts))
_build_fast2=FunctionType(_code,globals(),argdefs=build.__defaults__)


def namespace_source_gate():
    packet_link={'path':str(NAMESPACE_PACKET),'sha256':p.sha(NAMESPACE_PACKET)}
    review_link={'path':str(NAMESPACE_REVIEW),'sha256':p.sha(NAMESPACE_REVIEW)}
    packet=c.checked(NAMESPACE_PACKET,packet_link['sha256']);review=c.checked(NAMESPACE_REVIEW,review_link['sha256'])
    c.require(packet['kind']=='native_CURRENT_FAST2_namespace_successors_v1_CPU_readiness'
        and packet['status']=='pass_CPU_source_scope_only'
        and review['kind']=='native_CURRENT_FAST2_namespace_successors_v1_independent_source_review'
        and review['status'] in ('pass','pass_CPU_source_scope_only') and review['independent_review'] is True
        and review['reviewed_packet']==packet_link and review['source_sha256']==packet['source_sha256'],
        'Exact independently reviewed fresh namespace-only source sidecar required')
    c.verify_pins(packet['source_sha256'])
    return {'CPU_candidate':packet_link,'independent_source_review':review_link,
        'source_sha256':{**packet['source_sha256'],str(NAMESPACE_PACKET.relative_to(R)):packet_link['sha256'],
            str(NAMESPACE_REVIEW.relative_to(R)):review_link['sha256']}}


def validate_manifest_without_writing(manifest):
    evidence=_namespace_evidence
    c.require(evidence is not None,'Fresh namespace source gate must precede original preflight')
    c.require(all(name not in manifest['source_sha256'] or manifest['source_sha256'][name]==digest
        for name,digest in evidence['source_sha256'].items()),'Original fresh source pins cannot be replaced')
    manifest['namespace_CPU_candidate']=evidence['CPU_candidate']
    manifest['namespace_independent_source_review']=evidence['independent_source_review']
    manifest['source_sha256'].update(evidence['source_sha256'])
    return _old_validate_manifest(manifest)


def build(args):
    global _namespace_evidence
    if args.update is not None:_namespace_evidence=namespace_source_gate()
    return _build_fast2(args)

if __name__=='__main__':main()
