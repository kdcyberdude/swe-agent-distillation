import json
from pathlib import Path
import sys
import tempfile
import unittest

PREP=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0,str(PREP))
from audit_cast_quality import device_provenance


class DeviceProvenance(unittest.TestCase):
    def check(self,root,fault=None):
        job=root/'job';run=root/'run';job.mkdir();(run/'performance').mkdir(parents=True)
        uuids=[f'GPU{i}' for i in range(6)];spec=dict(serving_gpu_uuids=uuids,image_id='fixture')
        launch=dict(gpus=list(range(6)),uuids=uuids,environment=dict(CUDA_VISIBLE_DEVICES=','.join(uuids)))
        if fault=='GPU6':launch['environment']['CUDA_VISIBLE_DEVICES']='GPU0,GPU1,GPU2,GPU3,GPU4,GPU6'
        if fault=='order':launch['uuids']=uuids[::-1]
        (job/'launch.json').write_text(json.dumps(launch));(run/'server_config.json').write_text(json.dumps(dict(tensor_parallel=1,pipeline_parallel=6,data_parallel=1,serving_image_id='fixture')))
        rows=['uuid,monotonic_seconds,vram_used_bytes']+[f'{u},1.5,{1 if fault=="VRAM" and i==5 else 3*2**30}' for i,u in enumerate(uuids)]
        (run/'performance/boards.csv').write_text('\n'.join(rows)+'\n')
        observed=dict(per_gpu={str(i):dict(uuid=u) for i,u in enumerate(uuids)})
        if fault=='counter':observed['per_gpu']['5']['uuid']='GPU6'
        if fault:
            with self.assertRaises(AssertionError):device_provenance(job,run,spec,1,2,observed)
        else:self.assertTrue(device_provenance(job,run,spec,1,2,observed)['verified'])

    def test_launch_and_actual_six_board_model_activity_verify_device_set(self):
        with tempfile.TemporaryDirectory() as name:self.check(Path(name))

    def test_wrong_card_order_counter_identity_or_missing_model_memory_rejected(self):
        for fault in ('GPU6','order','counter','VRAM'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as name:self.check(Path(name),fault)


if __name__=='__main__':unittest.main()
