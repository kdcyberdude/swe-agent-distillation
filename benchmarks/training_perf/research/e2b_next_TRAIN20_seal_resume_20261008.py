"""Preseal next original TRAIN task from frozen metadata; no task outcomes."""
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
ref = lambda p: dict(path=str(Path(p).absolute()),sha256=sha(p))


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(55)
    began = time.monotonic()
    prior_path = HERE/'e2b-next-TRAIN19-independent-selection-resume-20261008-prespec-v1.json'
    assert sha(prior_path) == '61325dad858fb5b2c638b66fdb186b7239d6c6b35ffb5e959331f1b2ed3804ad'
    prior = json.loads(prior_path.read_text())
    partition = ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'
    index,dataset = ROOT/'benchmarks/task_ids.json',ROOT/'data/tasks.jsonl'
    assert sha(partition) == '24ad5937af746e439a5e46d031993f7b1a513c4e994a9b02996b5c0b094b0203'
    assert sha(index) == '6fd3fd0d2d1369fbb13740d7c5520a480018a2c7527e1b9b9677aafddae6fa93'
    assert sha(dataset) == prior['sources'][str(dataset)]
    roles = {task['instance_id']:label for label,clusters in json.loads(partition.read_text())['partitions'].items()
             for cluster in clusters for task in cluster['tasks']}
    ids = json.loads(index.read_text())
    selected = min((number,task) for number,task in enumerate(ids,1) if number > 19 and roles.get(task) == 'train')
    number,task_id = selected
    assert selected == (20,'rich_3777')
    matches = [(line_number,raw,json.loads(raw)) for line_number,raw in enumerate(dataset.read_bytes().splitlines(),1)
               if json.loads(raw).get('instance_id') == task_id]
    assert len(matches) == 1
    line_number,raw,task = matches[0]
    assert task['repo'] == 'Textualize/rich' and task['base_commit'] == '49117ced6648a432d85951f72dce777038f6ce09'
    snapshot = ROOT/'data/snapshots'/(task_id+'.tgz')
    spec = dict(schema='next_original_SMALL_TRAIN_K6_independent_selection_v1',status='HELD_RESET_AND_ROOT_ADMISSION_PENDING',
        default_off=True,dispatch_admitted=False,task_number=number,instance_id=task_id,
        selection_rule='Smallest canonical number>19 belonging to original frozen v3 TRAIN partition; no outcomes or rewards used.',
        sources={str(p):sha(p) for p in (partition,index,dataset)},
        inherited_recipe_prespec=ref(prior_path),
        dataset_row=dict(path=str(dataset),line_number=line_number,raw_line_sha256=hashlib.sha256(raw).hexdigest(),
            raw_line_encoding='UTF8 line without newline',repo=task['repo'],base_commit=task['base_commit'],created_at=task['created_at']),
        snapshot_stat=dict(path=str(snapshot),compressed_size_bytes=snapshot.stat().st_size),
        previous_complete_original_group=dict(task_number=19,instance_id='rich_4070',
            qualification_source='Root reports actual TRAIN19 strict C0 original K6 uniform skip; no outcome file was opened for this selection.',
            exact_receipt_and_result_binding_required_at_root_admission=True),
        seeds=prior['seeds'],group_size=prior['group_size'],collection_limits=prior['collection_limits'],
        collection_resource_proposal=prior['collection_resource_proposal'],initial_policy_unchanged=True,
        summary_input_protocol=prior['summary_input_protocol'],Docker_image_alias_contract=prior['Docker_image_alias_contract'],
        original_strict_binary_grader_unchanged=True,task8_specific_SyntaxError_classifier_carried=False,
        variance_assumed=False,reward_selection_or_fabrication=False,selected_task_outcomes_or_any_outcome_files_read=False,
        retained_matching_upstream_or_reset_witnesses=[],
        witness_search_scope='No retained-witness content search performed; no claim that a matching witness does not exist.',
        reset_resource_proposal=dict(CPU=44,threads=1,AS_and_process_tree_RSS_bytes=256*2**20,worker_seconds=110,outer_seconds=120,
            temporary_folders=1,temporary_disk_bytes=2**30,network_requests=1,
            primary_url='https://api.github.com/repos/'+task['repo']+'/git/commits/'+task['base_commit'],
            GPU_Docker_tests_framework_calls=0,reset_dispatch_allowed=False),
        facade_readiness=dict(qualified_generic_Rich_generation_source=ref(HERE/'e2b_next_TRAIN19_generate_resume_20261008.py'),
            qualified_generic_Rich_generation_proof=ref(HERE/'e2b-next-TRAIN19-generation-proof-resume-20261008-v1.json'),
            materialization_requires_actual_new_exact_reset=True,actual_new_facades_generated=False,
            whole_source_inverse_and_negative_task_binding_proof_required_before_collection=True),
        dispatch_dependencies=['Root allocation before exact snapshot/upstream reset',
            'Earned clean reconstructed HEAD/exact upstream tree and snapshot identity',
            'Qualified generic Rich facade metadata inverse and negative task/source binding proof',
            'Root exact prior19 receipt, source/recipe/image/lease/resource admission; no prior records relabelled as new20 group'],
        GPU_Docker_network_or_snapshot_extraction_calls=0,selection_source=ref(__file__),
        CPU=dict(affinity=[44],math_threads=1,AS_RSS_limit_bytes=128*2**20,
                 actual_VmHWM_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began))
    assert spec['seeds'] == list(range(731731,731737)) and spec['group_size'] == 6
    output = HERE/'e2b-next-TRAIN20-independent-selection-resume-20261008-prespec-v1.json'
    with output.open('x') as stream:json.dump(spec,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(status='SEALED_HELD_METADATA_SELECTION',prespec=ref(output),selected=selected)))


if __name__ == '__main__':main()
