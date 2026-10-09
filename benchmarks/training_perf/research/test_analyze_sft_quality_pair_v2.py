"""CPU-only checks of archived protocol derivation and DTensor export readout."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import analyze_sft_quality_pair_v2 as analysis

ROOT=Path(__file__).resolve().parents[3]
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def frozen_item():
    path=JOBS/'sft31_six_varying_quality_native_v1_r6'
    return {'path':path,'job':json.loads((path/'job.json').read_text()),'result':None}


def with_rows(item):
    protocol=analysis.derive_protocol(item)
    command=item['job']['command'];name=analysis.argument(command,'inputs')
    batches=analysis.read(item['path']/'sources'/item['job']['source_sha256'][name])['batches']
    result={'inputs_sha256':protocol['training_inputs_sha256'],'input_helper_sha256':analysis.SCHEDULE_SHA,
        'measurement_scope':protocol['scope'],'trajectory':True,'full_adapter_export':True,'per_rank':[],
        'aggregate':[],'measured_loop':{'updates':6,'input_tokens':58910,'target_tokens':2365}}
    for rank in range(6):
        rows=[]
        for repetition in range(7):
            index=max(0,repetition-1);b=batches[index];e=b['examples'][rank]
            rows.append({'repetition':repetition,'warmup':repetition==0,'batch_index':index,
                'batch_sha256':protocol['scope']['batch_sha256'][index],'global_input_tokens':b['global_input_tokens'],
                'global_target_tokens':b['global_target_tokens'],'input_tokens':len(e['input_ids']),
                'target_tokens':e['target_tokens'],'optimizer_step':max(1,repetition),'profiled':False,
                'adapter_grad_norm':1.,'nonzero_lora_a_gradient_count':int(repetition>=2)})
        result['per_rank'].append({'rank':rank,'rows':rows})
    for index,b in enumerate(batches):
        result['aggregate'].append({'repetition':index+1,'batch_index':index,
            'batch_sha256':protocol['scope']['batch_sha256'][index],
            'input_tokens':b['global_input_tokens'],'target_tokens':b['global_target_tokens']})
    item['result']=result
    return item


def write_tensor_file(path,header,payload):
    data=json.dumps(header,separators=(',',':')).encode()
    path.write_bytes(struct.pack('<Q',len(data))+data+payload)


class ProtocolTests(unittest.TestCase):
    def test_missing_manifest_protocol_is_derived_from_frozen_archive(self):
        item=frozen_item();self.assertNotIn('protocol',item['job'])
        result=analysis.derive_protocol(item)
        self.assertEqual((result['input_tokens'],result['target_tokens']),(58910,2365))
        self.assertEqual(result['scope']['measured_batch_indices'],list(range(6)))
        self.assertEqual(len(set(result['scope']['batch_sha256'])),6)
        self.assertIs(analysis.bootstrap,analysis.v1.bootstrap)
        self.assertEqual(analysis.sha(Path(analysis.v1.__file__)),analysis.V1_SHA)

    def test_missing_duplicate_or_changed_launch_flags_rejected(self):
        for flag in ('--trajectory','--export-adapters'):
            item=frozen_item();item['job']['command'].remove(flag)
            with self.assertRaisesRegex(ValueError,'flags'):analysis.derive_protocol(item)
        item=frozen_item();item['job']['command']+=['--repeats','6']
        with self.assertRaisesRegex(ValueError,'duplicate'):analysis.derive_protocol(item)
        item=frozen_item();command=item['job']['command'];command[command.index('--repeats')+1]='4'
        with self.assertRaisesRegex(ValueError,'Six continuous'):analysis.derive_protocol(item)
        item=frozen_item();command=item['job']['command'];command[command.index('--quality-inputs-sha256')+1]='0'*64
        with self.assertRaisesRegex(ValueError,'heldout pin'):analysis.derive_protocol(item)

    def test_mask_or_token_totals_change_rejected(self):
        item=frozen_item();name=analysis.argument(item['job']['command'],'inputs')
        fixture=analysis.read(item['path']/'sources'/item['job']['source_sha256'][name])
        bad=copy.deepcopy(fixture);bad['batches'][0]['examples'][0]['loss_start']+=1
        with patch.object(analysis,'read',return_value=bad):
            with self.assertRaisesRegex(ValueError,'mask'):analysis.derive_protocol(item)
        bad=copy.deepcopy(fixture);bad['batches'][0]['global_target_tokens']+=1
        with patch.object(analysis,'read',return_value=bad):
            with self.assertRaisesRegex(ValueError,'totals'):analysis.derive_protocol(item)
        bad=copy.deepcopy(fixture);bad['batches'][1]['batch_index']=0
        with patch.object(analysis,'read',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Batch index'):analysis.derive_protocol(item)

    def test_measured_row_adam_and_nonzero_a_validation(self):
        good=with_rows(frozen_item());analysis.derive_protocol(good)
        mutations=[('optimizer_step',1),('batch_index',0),('input_tokens',1),('nonzero_lora_a_gradient_count',0)]
        for key,value in mutations:
            bad=copy.deepcopy(good);bad['result']['per_rank'][2]['rows'][2][key]=value
            with self.assertRaises(ValueError,msg=key):analysis.derive_protocol(bad)
        bad=copy.deepcopy(good);bad['result']['measured_loop']['input_tokens']+=1
        with self.assertRaisesRegex(ValueError,'loop counts'):analysis.derive_protocol(bad)

    def test_local_dtensor_export_geometry_and_raw_adam_step(self):
        name='layers.0.q_proj.lora_A.weight'
        with tempfile.TemporaryDirectory() as tmp:
            worker=Path(tmp)/'worker';worker.mkdir()
            write_tensor_file(worker/'adapters.full.safetensors',
                {name:{'dtype':'BF16','shape':[1],'data_offsets':[0,2]}},b'\x80\x3f')
            observed=[]
            for rank in range(6):
                tensor_header={'parameter_0':{'dtype':'BF16','shape':[1],'data_offsets':[0,2]},
                    'optimizer_0_step':{'dtype':'F32','shape':[],'data_offsets':[2,6]}}
                write_tensor_file(worker/f'rank{rank}.training-state.safetensors',tensor_header,b'\x80\x3f'+struct.pack('<f',6.))
                param={'global_shape':[1],'local_shape':[1],'dtype':'torch.bfloat16','distributed':True,
                    'parameter_name':name,'placements':['Replicate()'],'mesh_ranks':list(range(6)),'mesh_coordinate':[rank]}
                step={'global_shape':[],'local_shape':[],'dtype':'torch.float32','distributed':False,
                    'parameter_name':name,'optimizer_key':'step'}
                metadata={'format':'sft_local_adapter_adam_state_v1','rank':rank,'world_size':6,
                    'full_adapter_file':'adapters.full.safetensors','parameter_names':[name],
                    'tensors':{'parameter_0':param,'optimizer_0_step':step}}
                (worker/f'rank{rank}.training-state.json').write_text(json.dumps(metadata))
                observed.append({'parameter_names':[name]})
            item={'path':Path(tmp),'result':{'model':'31b','per_rank':observed}}
            proof=analysis.verify_export(item)
            self.assertEqual(len(proof),6);self.assertTrue(all(p['all_exported_Adam_steps']==6 for p in proof))
            write_tensor_file(worker/'rank2.training-state.safetensors',tensor_header,b'\x80\x3f'+struct.pack('<f',5.))
            with self.assertRaisesRegex(ValueError,'Adamstep6'):analysis.verify_export(item)
            write_tensor_file(worker/'rank2.training-state.safetensors',tensor_header,b'\x80\x3f'+struct.pack('<f',6.))
            path=worker/'rank3.training-state.json';metadata=json.loads(path.read_text());metadata['tensors']['parameter_0']['mesh_coordinate']=[0];path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'mesh'):analysis.verify_export(item)


if __name__=='__main__':unittest.main(verbosity=2)
