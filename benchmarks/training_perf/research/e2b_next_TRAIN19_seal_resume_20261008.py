"""Preseal the next canonical original TRAIN selection using metadata only."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: {'path':str(Path(p).absolute()),'sha256':sha(p)}


def main():
    assert sorted(os.sched_getaffinity(0))==[47] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(55)
    began=time.monotonic()
    partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'
    index=ROOT/'benchmarks/task_ids.json';dataset=ROOT/'data/tasks.jsonl'
    assert sha(partition)=='24ad5937af746e439a5e46d031993f7b1a513c4e994a9b02996b5c0b094b0203'
    assert sha(index)=='6fd3fd0d2d1369fbb13740d7c5520a480018a2c7527e1b9b9677aafddae6fa93'
    roles={task['instance_id']:label for label,clusters in json.loads(partition.read_text())['partitions'].items()
        for cluster in clusters for task in cluster['tasks']}
    ids=json.loads(index.read_text())
    selected=min((number,task) for number,task in enumerate(ids,1) if number>17 and roles.get(task)=='train')
    number,task_id=selected
    assert (number,task_id)==(19,'rich_4070') and roles['rich_3061']=='test'
    matches=[(number,line,json.loads(line)) for number,line in enumerate(dataset.read_bytes().splitlines(),1)
        if json.loads(line).get('instance_id')==task_id]
    assert len(matches)==1
    line_number,raw,task=matches[0]
    snapshot=ROOT/'data/snapshots'/(task_id+'.tgz')
    spec={'schema':'next_original_SMALL_TRAIN_K6_independent_selection_v1','status':'HELD_RESET_AND_ROOT_ADMISSION_PENDING',
        'default_off':True,'dispatch_admitted':False,'task_number':number,'instance_id':task_id,
        'selection_rule':'Smallest canonical number>17 belonging to original frozen v3 TRAIN partition. No outcomes or rewards used;18 rich_3061 excluded as original TEST.',
        'sources':{str(p):sha(p) for p in (partition,index,dataset)},
        'dataset_row':{'path':str(dataset),'line_number':line_number,'raw_line_sha256':hashlib.sha256(raw).hexdigest(),
            'raw_line_encoding':'UTF8 line without newline','repo':task['repo'],'base_commit':task['base_commit'],'created_at':task['created_at']},
        'snapshot_stat':{'path':str(snapshot),'compressed_size_bytes':snapshot.stat().st_size},
        'previous_complete_original_group':{'path':str(HERE/'e2b-next-TRAIN17-readout-resume-20261008-result-v1.json'),
            'sha256':'a978612438fdaaa84811157762990df38545feca2767c23bf7a1c98327b4c3af',
            'qualification_source':'Parent already earned and admitted the exact original actual TRAIN17 strict K6 uniform skip. This selection did not read outcome files.'},
        'seeds':list(range(731731,731737)),'group_size':6,
        'collection_limits':{'episode_seconds':120,'steps':8,'output_tokens':512,'context':32768,'learner_sequence_guard':8192,
            'tool_seconds':30,'compaction_threshold':16384,'summary_max_tokens':512,'temperature':1.,'top_p':1.},
        'initial_policy_unchanged':True,'summary_input_protocol':'summary_original_prepare_messages_projection_v1',
        'Docker_image_alias_contract':'Original gemma-swe-sandbox:public plus separate accepted digest check',
        'original_strict_binary_grader_unchanged':True,'task8_specific_SyntaxError_classifier_carried':False,
        'variance_assumed':False,'reward_selection_or_fabrication':False,'selected_task_outcomes_or_any_outcome_files_read':False,
        'retained_matching_upstream_or_reset_witnesses':[],
        'witness_search_scope':'No rich_4070/fc41075a... matches in retained research upstream/reset-evidence/snapshot-identity JSON namespaces; no broad absence claim.',
        'reset_resource_proposal':{'CPU':47,'threads':1,'AS_and_process_tree_RSS_bytes':256*2**20,'worker_seconds':110,'outer_seconds':120,
            'temporary_folders':1,'temporary_disk_bytes':2**30,'network_requests':1,'primary_url':'https://api.github.com/repos/'+task['repo']+'/git/commits/'+task['base_commit'],
            'GPU_Docker_tests_framework_calls':0,'reset_dispatch_allowed':False},
        'collection_resource_proposal':{'GPU':[0],'CPU_threads':5,'math_threads':2,'RAM_GiB':64,'GPU_added_memory_MiB':30000,
            'parent_seconds':1200,'controller_seconds':1290,'queue_seconds':1320,'dispatch_allowed':False},
        'dispatch_dependencies':['Root allocation before exact snapshot/upstream reset','Earned clean reconstructed HEAD/exact upstream tree and snapshot identity',
            'Source-only qualified generic Rich facade/inverse/negative binding proof','Root source/recipe/image/lease/resource admission; no old17 records as new19 group'],
        'GPU_Docker_network_or_snapshot_extraction_calls':0,'selection_source':ref(__file__),
        'CPU':{'affinity':[47],'math_threads':1,'AS_RSS_limit_bytes':128*2**20,'actual_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-began}}
    output=HERE/'e2b-next-TRAIN19-independent-selection-resume-20261008-prespec-v1.json'
    with output.open('x') as stream:json.dump(spec,stream,indent=2,sort_keys=True);stream.write('\n')
    signal.alarm(0);print(json.dumps({'status':'SEALED_HELD_METADATA_SELECTION','prespec':ref(output),'selected':selected}))


if __name__=='__main__':main()
