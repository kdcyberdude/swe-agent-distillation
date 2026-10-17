from pathlib import Path
import re
import unittest
from tasks import descriptor,emit_registration,require_registered_task,MissingOriginalQATTask,TASK_NAME


class TaskTests(unittest.TestCase):
    def test_actual_downprojection_ABI_keeps_original_packing_and_scales(self):
        for cc in (89,120):
            out=descriptor(1,5376,21504,target_cc=cc)
            self.assertEqual(out['inputs'][1]['shape'],(5376,2688))
            self.assertEqual(out['inputs'][2]['shape'],(5376,672))
            self.assertLessEqual(len(out['inputs']),8)
            self.assertLessEqual(len(out['outputs']),3)
            self.assertEqual(out['params']['unsigned_offset'],8)

    def test_pinned_registry_reproduces_missing_task_before_GPU(self):
        path=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage/src/kernel/task_register.cc')
        source=path.read_text()
        names=set(re.findall(r'"([A-Za-z0-9_]+)"',source))
        self.assertNotIn(TASK_NAME,names)
        with self.assertRaisesRegex(MissingOriginalQATTask,'Missing gemma31b_original_qat_group32_v1'):
            require_registered_task(names)
        self.assertIn('kernel::linear_kernel<bfloat16',source)

    def test_supported_registry_registration_preserves_buffer_objects(self):
        calls=[]
        class Graph:
            def register_model_task(self,task,inputs,outputs):calls.append((task,inputs,outputs));return 'registered'
        buffers=[object() for _ in range(4)]
        result=emit_registration(Graph(),*buffers,m=1,n=5376,k=21504,target_cc=89,registry_names={TASK_NAME})
        self.assertEqual(result,'registered')
        self.assertEqual(calls[0][1],buffers[:3]);self.assertEqual(calls[0][2],buffers[3:])

    def test_layout_conversion_and_precision_substitutions_rejected(self):
        for kwargs in [dict(storage_layout='marlin'),dict(bias=True),dict(target_cc=100)]:
            settings=dict(target_cc=89);settings.update(kwargs)
            with self.assertRaises(ValueError):descriptor(1,5376,21504,**settings)
        with self.assertRaises(ValueError):descriptor(1,5376,21503,target_cc=89)


if __name__=='__main__':unittest.main()
