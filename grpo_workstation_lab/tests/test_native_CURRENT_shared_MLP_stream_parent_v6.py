"""Actual inherited main packet gate on tiny real files, before any live work."""
import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v5 as inherited
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v6 as parent


class CPU(inherited.CPU):
    def setUp(self):
        self.module_binding_v6=patch.object(inherited,'parent',parent);self.module_binding_v6.start()
        super().setUp()

    def tearDown(self):super().tearDown();self.module_binding_v6.stop()

    def test_actual_main_packet_protocol_before_dry_build_and_no_live_gate(self):
        required={node.slice.value for node in ast.walk(parent._cli) if isinstance(node,ast.Subscript)
            and isinstance(node.value,ast.Name) and node.value.id=='packet' and isinstance(node.slice,ast.Constant)}
        self.assertEqual(required,{'CPU_checks_status','CUDA_initialized','source_sha256'})
        packet=parent.c.load(parent.G/'reports/native_CURRENT_shared_MLP_stream_parent_v4_CPU_readiness.json')
        self.assertTrue(required<=set(packet))
        with tempfile.TemporaryDirectory(dir=parent.G/'tests',prefix='CURRENT_main_packet_CPU_') as directory:
            root=parent.Path(directory);source=root/'synthetic_source.py';source.write_text('# bounded actual source gate fixture\nx=1\n')
            packet['source_sha256']={str(source.relative_to(parent.R)):parent.p.sha(source)}
            path=root/'packet.json'
            def invoke():
                path.write_text(json.dumps(packet))
                argv=[parent.__file__,'--execute','--parent-packet-sha',parent.p.sha(path),
                    '--controlled-arm','candidate','--id','RESUMNATIVEK6UPDATECURRENTFAST2']
                with patch.object(parent,'PARENT_PACKET',path),patch.object(sys,'argv',argv), \
                        patch.object(parent,'build',return_value=(None,{'status':'CPU_fixture_dry_build_only'})) as build, \
                        patch.object(parent,'execute') as execute,patch.object(parent.c,'live_preflight') as live, \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    parent.main()
                    build.assert_called_once();execute.assert_not_called();live.assert_not_called()
                    self.assertFalse(json.loads(out.getvalue())['launch_admitted'])
            invoke()
            packet.pop('CPU_checks_status')
            with self.assertRaises(KeyError):invoke()

if __name__=='__main__':unittest.main()
