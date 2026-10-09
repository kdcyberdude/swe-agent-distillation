"""Append-only completion-ID retry; no actual retained density audit or dispatch."""
import ast
import json
from pathlib import Path
import resource
import sys
import time

import grpo31_SHARED_BASE_retained_CPU_prepare_resume_20261008 as packet
import grpo31_SHARED_BASE_retained_CPU_readout_v2_resume_20261008 as retry


class StopBeforeDensity(BaseException):
    pass


def main():
    began = time.monotonic()
    packet.require(sorted(packet.os.sched_getaffinity(0)) == [45], 'CPU45 bounded source proof')
    worker = Path(retry.__file__).resolve()
    compile(packet.small(worker), str(worker), 'exec')
    namespace = retry.prepared()
    namespace['read'] = packet.read
    namespace['sha'] = lambda path: packet.link(path)['sha256']
    sys.path.insert(0, str(namespace['ADAPTERS']))
    artifact = packet.ARTIFACT
    manifest = packet.read(artifact/'manifest.json'); owner = packet.read(artifact/'parent_owned_v1.json')
    resident = packet.read(artifact/'resident/resident-pp0-875299.json')
    def stop(*args):
        raise StopBeforeDensity()
    positives = []
    for role in ('capacity', 'summary'):
        packet.READ_BYTES += sum((artifact/role/name).stat().st_size for name in ('request-body.raw.json','response-body.raw.json'))
        try:
            namespace['receipt_case'](artifact, role, manifest, owner, resident, stop, None)
        except StopBeforeDensity:
            positives.append(role)
        else:
            raise ValueError('Stop exactly before original selected CURRENT density evaluation')
    source = packet.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py'
    tree = ast.parse(packet.small(source))
    mapping = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'request_id_item' for target in node.targets)
        and ast.unparse(node) == "request_id_item = f'{request_id}-{i}'"]
    packet.require(len(mapping) == 1, 'Exact installed completion prompt-index request identity')
    values = {'request_id': 'cmpl-fixture', 'i': 0}
    exec(compile(ast.Module(body=mapping, type_ignores=[]), str(source), 'exec'), values)
    body = {'n':1,'prompt':[7]}; response = {'id':'cmpl-fixture','object':'text_completion','choices':[{'index':0}]}
    packet.require(retry.qualified_request_id('capacity',body,response) == values['request_id_item'], 'Original mapping fixture')
    negatives=[]
    for label,b,r in [('n2',dict(body,n=2),response),('batched_prompt',dict(body,prompt=[[7]]),response),
        ('choice1',body,dict(response,choices=[{'index':1}]))]:
        try:
            retry.qualified_request_id('capacity',b,r)
        except ValueError:
            negatives.append(label)
        else:
            raise ValueError('Only original single prompt/choice0 may bind indexed terminal')
    failed = packet.JOB.parent/'grpo31_SHARED_BASE_PP1_retained_CPU_readout_resume_20261008_v1'
    receipt = packet.read(failed/'receipt.json')
    log = packet.small(failed/'log.txt').decode()
    packet.require(receipt['exit_code'] == 1 and 'One returned native terminal' in log, 'Retain actual first CPU readout failure')
    terminal_rows = [packet.read(path) for path in (artifact/'capture').glob('terminal-*.json')]
    packet.require(len(terminal_rows)==2, 'Both original terminals retained; no dropped duplicate')
    mismatch = packet.write(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-v1-ID-mismatch-receipt-v1.json'),
        dict(schema='shared_BASE_retained_CPU_v1_completion_ID_mismatch_v1', previous_CPU_receipt=packet.link(failed/'receipt.json'),
            previous_CPU_log=packet.link(failed/'log.txt'), original_GPU_C1_unchanged=True,
            capacity_HTTP_id='cmpl-91259f650e8cf027', capacity_native_external_id='cmpl-91259f650e8cf027-0',
            original_completion_source=packet.link(source), source_assignment=ast.unparse(mapping[0]),
            actual_terminal_count=2, terminal_metadata=[{k:row[k] for k in ('request_id','native_request_id','finish_reason')} for row in terminal_rows],
            first_failure_before_parity=True, no_terminal_or_failed_row_omitted=True))
    proof = packet.write(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-source-proof-v2.json'),
        dict(schema='shared_BASE_retained_CPU_v2_source_proof_v1', reader=packet.link(worker),
            proof_source=packet.link(Path(__file__).resolve()), original_failed_reader=packet.link(Path(retry.prior.__file__).resolve()),
            original_completion_source=packet.link(source), inverse_AST_one_completion_ID_seam=True,
            actual_required_HTTP_native_binding_before_density=positives, wrong_n_batch_choice_negatives=negatives,
            density_math_or_thresholds_changed=False, actual_full_retained_readout_executed=False,
            source_boundary='Both unchanged actual receipt_case bodies executed through real original token/HTTP/sampling join and stopped immediately before original CURRENT density; no GPU/model/large payload hash.',
            CPU={'affinity':[45],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
                'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                'read_bytes':packet.READ_BYTES}, GPU_HTTP_framework_service_calls=0))
    prep = packet.read(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-preparation-v1.json'))
    sources = dict(prep['source_sha256'])
    held_old = packet.HERE/(packet.PREFIX+'-CPU-retained-readout-preparation-v1.json')
    for item in [packet.link(worker),packet.link(Path(__file__).resolve()),packet.link(held_old),mismatch,proof,
        *[packet.link(failed/name) for name in ('receipt.json','launch.json','job.json','log.txt')],
        packet.link(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-admitted-plan-v1.json'))]:
        sources[item['path']] = item['sha256']
    actual = namespace['ACTUAL']
    label='grpo31_SHARED_BASE_PP1_retained_CPU_readout_resume_20261008_v2'
    prep.update(reader=packet.link(worker), CPU_job_label=label, CPU_source_proof=proof,
        retained_previous_CPU_C1=mismatch, original_completion_ID_mapping_source=packet.link(source),
        source_sha256=dict(sorted(sources.items())))
    prep['root_admission']['actual_AP_path']=str(actual)
    preparation = packet.write(namespace['PREP'],prep)
    mf=packet.read(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-manifest-preparation-v1.json'))
    mf.update(label=label,command=['/usr/bin/python3',str(worker),'--run','--plan',str(actual),
        '--output',str(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-result-v2.json'))],
        source_sha256=dict(prep['source_sha256'],**{preparation['path']:preparation['sha256']}))
    manifest=packet.write(packet.HERE/(packet.PREFIX+'-CPU-retained-readout-manifest-preparation-v2.json'),mf)
    print(json.dumps({'preparation':preparation,'manifest_preparation':manifest,'proof':proof,'mismatch':mismatch,
        'source_count':len(prep['source_sha256']),'manifest_source_count':len(mf['source_sha256']),'read_bytes':packet.READ_BYTES}))


if __name__ == '__main__':
    main()
