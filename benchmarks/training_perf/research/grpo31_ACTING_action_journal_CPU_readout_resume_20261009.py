"""Original native/CURRENT checks plus strict executed-invocation journal joins."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_ACTING_observer_profile_CPU_readout_v2_resume_20261009 as old
import grpo31_ACTING_observer_profile_action_journal_resume_20261009 as codec

base = old.prior
HERE, ROOT = base.HERE, base.ROOT
PREFIX = 'grpo31-ACTING-action-journal-'
MODES = ('control','journal')
require, sha, read = base.require, base.sha, base.read


def route(mode):
    require(mode in MODES, 'One fresh original ACTING pair mode')
    return (HERE/(PREFIX+'CPU-'+mode+'-ready-preparation-v1.json'),
        HERE/(PREFIX+'CPU-'+mode+'-admitted-plan-v1.json'), HERE/(PREFIX+'CPU-'+mode+'-result-v1.json'))


def retained_assess():
    node = copy.deepcopy(next(node for node in ast.parse(Path(base.__file__).read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name=='assess'))
    original = copy.deepcopy(node); replacements = []
    for parent in ast.walk(node):
        if isinstance(parent,ast.Compare) and ast.unparse(parent.left)=='len(timing)':
            require(len(parent.comparators)==1 and isinstance(parent.comparators[0],ast.IfExp), 'One old timing coverage predicate')
            replacements.append((parent,parent.comparators[0])); parent.comparators[0]=ast.Constant(0)
    routed=copy.deepcopy(node)
    for parent,value in replacements:parent.comparators[0]=value
    require(len(replacements)==1 and ast.dump(node,include_attributes=False)==ast.dump(original,include_attributes=False),
        'Only removed profile timing expectation; all native/CURRENT/cleanup body unchanged')
    namespace=dict(base.__dict__,receipt_reader=old.receipt_reader)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[routed],type_ignores=[])),__file__,'exec'),namespace)
    return namespace['assess']


def assess(plan):
    result=retained_assess()(plan); artifact=Path(plan['artifact']); folder=artifact/'action-journal'
    if plan['mode']=='control':
        require(not folder.exists(), 'Original control has no journal observer installation')
        result['original_file_fsync_control']=True; return result
    require(folder.is_dir() and not folder.is_symlink(), 'Actual new resident journal retained')
    residents=list((artifact/'resident').glob('resident-pp0-*.json')); resident=read(residents[0]); pid=resident['pid']
    paths=[folder/('actions-'+str(pid)+'.journal'),folder/('install-'+str(pid)+'.json'),folder/('completed-'+str(pid)+'.json')]
    require({path.name for path in folder.iterdir()}=={path.name for path in paths}
        and all(path.is_file() and not path.is_symlink() for path in paths), 'Exact journal/installer/executed completion inventory')
    require(paths[0].stat().st_size<=8*2**20,'Original bounded journal quota')
    sealed={str(path):sha(path) for path in paths}
    installed,completed=read(paths[1]),read(paths[2]); binding=installed['binding']; manifest=read(artifact/'manifest.json')
    source=plan['journal_writer_source']; runtime=read(plan['runtime_preparation']['path'])
    require(installed['schema']=='ACTING_action_journal_install_v1'
        and completed['schema']=='ACTING_action_journal_executed_fsync_completion_v1'
        and binding==completed['binding'] and binding['pid']==pid
        and binding['invocation_id']==result['physical_owner']['invocation_id']
        and binding['service_manifest_sha256']==sha(artifact/'manifest.json')
        and binding['source_vector_sha256']==hashlib.sha256(codec.canonical(manifest['source_sha256'])).hexdigest()
        and binding['writer_source_sha256']==source['sha256']==sha(source['path'])
        and binding['framing_source_sha256']==sha(codec.__file__)
        and binding['runtime_admission_sha256']==manifest['acting_observer_profile_admission']['sha256']
        and binding['base_checkpoint_sha256']==base.original.BASE_SHA
        and binding['density_basis']==base.original.BASIS
        and binding['runtime_preparation_sha256']==plan['runtime_preparation']['sha256']
        and binding['request_body_sha256']==runtime['request_body_sha256']
        and installed['actual_CPU_screen_C0']==runtime['CPU_screen_C0']
        and installed['intermediate_file_fsync_return_order_changed'] is True,
        'Actual installed executed resident/PID/invocation/source/CPU gate binding')
    native=result['ACTING']['native_request_id']; records,tail=codec.recover(paths[0].read_bytes(),binding)
    require(tail is None and len(records)==completed['successful_action_fsync_ack_count']==result['ACTING']['tokens']
        and completed['native_request_id']==native and completed['pending_actions']==0
        and completed['last_acknowledged_frame_sha256']==records[-1]['frame_sha256']
        and completed['journal_sha256']==sealed[str(paths[0])]
        and completed['complete_frame_alone_proves_fsync_return'] is False
        and completed['native_terminal_side_receipts_unchanged'] is True,
        'Successful actual invocation fsync acknowledgement and original native terminal join')
    for position,action in enumerate(records):
        for row in action['records']:
            path=artifact/'capture'/row['name']
            require(result['late_sealed_source_sha256'].get(str(path))==hashlib.sha256(row['payload']).hexdigest()
                and path.read_bytes()==row['payload'], 'Every original contemporaneous record equals authoritative committed bytes')
    for path,digest in sealed.items():require(sha(path)==digest,'Journal changed during strict CPU verification')
    result['journal']=dict(committed_actions=len(records),binding=binding,executed_completion=completed,
        late_sealed_source_sha256=sealed,exact_original_materialized_records=True,
        original_individual_intermediate_file_fsync_order_preserved=False,
        new_complete_action_durability_qualified_for_actual_fixed_call=True)
    return result


def main():
    namespace=dict(base.__dict__,__file__=str(Path(__file__).resolve()),MODES=MODES,route=route,assess=assess)
    function=FunctionType(base.main.__code__,namespace,base.main.__name__,base.main.__defaults__,base.main.__closure__)
    function()


if __name__=='__main__':main()
