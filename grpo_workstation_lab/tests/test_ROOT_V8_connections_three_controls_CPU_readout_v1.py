"""Tiny immutable metadata fixtures only; no operator trace or tensor payloads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reader',LAB/'reports/ROOT_V8_connections_three_controls_CPU_readout_v1.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


def fixture():
    # Actual CLOSED small rank/owner schema; all new metadata is memory-only.
    old=reader.checked({'path':str(LAB/'experiments/V8THIRTYTWOSTREAMSIXASYNCV1/root_actual_component_closed_v1.json'),
        'sha256':'1e05f3f60266854cee43bb193a11a2a3f1a641d6d35c73ef168e2d7f99939b2a'})
    control,preparation=reader.controls(); lookup={}; arms=[]; items=[]
    preceding={'path':'fixture-previous-qualifier','sha256':'a'*64}
    for index,(arm,connections,ident,port) in enumerate(zip(reader.ARMS,reader.CONNECTIONS,reader.IDS,reader.PORTS)):
        output=reader.G/'experiments'/ident; closed=copy.deepcopy(old)
        owner=copy.deepcopy(reader.checked(old['owner']));owner['unit']='grpo-lab-'+ident.lower()+'.service'
        owner['main_pid']+=index+1;owner['main_start_ticks']+=index+1;owner['invocation_id']=str(index)*32
        manifest=copy.deepcopy(reader.checked(old['manifest']));env={'CUDA_DEVICE_MAX_CONNECTIONS':str(connections),'CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'}
        manifest.update(kind='ROOT_V8_connections_fixed_six_async_manifest_v1',id=ident,unit=owner['unit'],connection_arm=arm,
            CUDA_connection_environment_before_Torch_required=env,preceding_closed_full_cycle_qualification={**preceding,'pending_CPU_only':False},
            CPU_preparation=control['parent_preparation'],worker_preparation=preparation['worker_preparation'],worker_independent_review=control['worker_review'])
        manifest['source_sha256'].update(reader.normalized(preparation['source_sha256']))
        manifest['source_sha256'][str(Path(control['parent_source']['path']).relative_to(reader.ROOT))]=control['parent_source']['sha256']
        manifest['command'] += [name+'='+value for name,value in env.items()];manifest['resource_request']['ports']=[port]
        terminal=copy.deepcopy(reader.checked(old['terminal']));terminal['owner']=owner
        result=copy.deepcopy(reader.checked(old['results']));result.update(kind='V8_connections_fixed_six_async_component_result_v1',
            connection_arm=arm,CUDA_connection_environment_before_Torch=env,main_pid=owner['main_pid'],main_start_ticks=owner['main_start_ticks'],invocation_id=owner['invocation_id'])
        result['rank_result_paths']=[str(output/f'rank-{rank}.json') for rank in range(6)]
        for key,value in [('owner',owner),('manifest',manifest),('terminal',terminal),('results',result)]:
            closed[key]={'path':f'fixture-{index}-{key}','sha256':'b'*64};lookup[closed[key]['path']]=value
        result['manifest_sha256']=closed['manifest']['sha256']
        closed['lease'].update(id=ident,unit=owner['unit'],main_pid_at_launch=str(owner['main_pid']),
            terminal_proof=closed['terminal']['path'],terminal_proof_sha256=closed['terminal']['sha256'])
        rows=[];closed['ranks']=[]
        for rank,ref in enumerate(old['ranks']):
            row=copy.deepcopy(reader.checked(ref));row.update(kind='V8_connections_fixed_six_async_rank_result_v1',source_sha256=manifest['source_sha256'],
                connection_arm=arm,CUDA_connection_environment_before_Torch=env,main_pid=owner['main_pid'],main_start_ticks=owner['main_start_ticks'],invocation_id=owner['invocation_id'],manifest_sha256=closed['manifest']['sha256'])
            for case,value in row['cases'].items():
                for phase,run in value['runs'].items():
                    run['timing']['backward_wall_seconds']=2. if index!=1 else 1.
                    run['raw_tensors']['path']=str(output/f'rank-{rank}'/case/f'{phase}.safetensors')
                value['profiles']['32']['operator_summary']={'path':str(output/f'rank-{rank}'/case/'operators-32.json'),'sha256':'c'*64,'bytes':100}
            newref={'path':str(output/f'rank-{rank}.json'),'sha256':'d'*64};closed['ranks'].append(newref);lookup[newref['path']]=row;rows.append(row)
        execution={'returncode':0,'argv':[control['parent_source']['path'],'--arm',arm,'--expected-connections',str(connections),'--preceding-qualification-sha',preceding['sha256']],
            'start':{'monotonic_ns':index*10+1},'end':{'monotonic_ns':index*10+5}}
        item={'arm':arm,'expected_connections':connections,'closed':{'path':str(output/'root_actual_component_closed_v1.json'),'sha256':'e'*64},
            'execution':{'path':f'fixture-{index}-execution','sha256':'f'*64}}
        lookup[item['closed']['path']]=closed;lookup[item['execution']['path']]=execution
        items.append(item);arms.append({'closed':closed,'owner':owner,'execution':execution,'result':result,'rows':rows})
    return control,preparation,preceding,lookup,items,arms


class Tests(unittest.TestCase):
    def test_hash_and_bounded_metadata_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'small.json';path.write_text('{"ok":true}')
            ref={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(reader.checked(ref),{'ok':True})
            with self.assertRaises(ValueError):reader.checked({**ref,'sha256':'0'*64})
            with self.assertRaises(ValueError):reader.checked(ref,1)
        self.assertNotIn('torch',sys.modules)

    def test_real_closed_schema_new_env_owner_and_cap_gates(self):
        control,prep,prior,lookup,items,arms=fixture()
        with patch.object(reader,'checked',side_effect=lambda ref,*args:lookup[ref['path']]):
            for index,item in enumerate(items):reader.load_arm(item,index,control,prep,prior)
            row=arms[1]['rows'][4]
            changes=[('GPU_uuid','wrong'),('CUDA_connection_environment_before_Torch',{'CUDA_DEVICE_MAX_CONNECTIONS':'8','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'}),('source_sha256',{})]
            for key,value in changes:
                old=row[key];row[key]=value
                with self.assertRaises(ValueError):reader.load_arm(items[1],1,control,prep,prior)
                row[key]=old
            timing=row['cases']['local']['runs']['thirtytwo']['timing'];old=timing['peak_reserved_bytes'];timing['peak_reserved_bytes']=12*2**30+1
            with self.assertRaises(ValueError):reader.load_arm(items[1],1,control,prep,prior)
            timing['peak_reserved_bytes']=old

    def test_real_sweep_ratios_and_all_caps_before_operator_reads(self):
        control,prep,prior,lookup,items,arms=fixture();reads=[]
        sequence={'kind':'ROOT_actual_V8_connections_three_cold_controls_closed_v1','status':'pass','control':reader.CONTROL,'arms':items,
            'preceding_qualification':prior,'complete':{'monotonic_ns':30}}
        kernels=[{'symbol':reader.PREDICATE[0]+reader.PREDICATE[1],'timestamp_us':i//2,'duration_us':2.,
            'launch_metadata':{'grid':[1,4,1],'block':[128,1,1],'stream':i%2}} for i in range(72)]
        def checked(ref,*args):
            if ref['path']==str(reader.FINAL):return sequence
            if ref==prior:return {'kind':'ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1','status':'pass','actual_CURRENT_P4_group5_cycle_correctness_qualified':True}
            reads.append(ref);return {'kernels':kernels}
        with patch.object(reader,'controls',return_value=(control,prep)),patch.object(reader,'load_arm',side_effect=arms),patch.object(reader,'checked',side_effect=checked):
            result=reader.run('0'*64)
        self.assertEqual(len(reads),36);self.assertEqual(len(result['rows']),12)
        self.assertTrue(all(row['cold32_C32_BW_over_mean_cold8_C32_BW']==.5 for row in result['rows']))
        self.assertEqual(result['rows'][0]['C32_max_kernel_activity_overlap_by_requested_connections'],dict.fromkeys(reader.ARMS,4))
        reads.clear();arms[2]['rows'][5]['cases']['local']['profiles']['32']['GPU_peak']['peak_reserved_bytes']=12*2**30+1
        with patch.object(reader,'controls',return_value=(control,prep)),patch.object(reader,'load_arm',side_effect=arms),patch.object(reader,'checked',side_effect=checked):
            with self.assertRaises(ValueError):reader.run('0'*64)
        self.assertEqual(reads,[])


if __name__=='__main__':unittest.main()
