"""APC observation cannot alter campaign results or bypass pre-generation readiness."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_qat_quality_apc as worker


class Observation(unittest.TestCase):
    def invoke(self,root,mode,*,cache_error=False,model_error=False):
        events=[];result=object()
        class Sampler:
            def __init__(self,path,port):
                self.path=path;self.port=port;events.append('start')
            def close(self):events.append('close')
        def cache(path):
            events.append('cache')
            if cache_error:raise ValueError('APC absent')
            return dict(APC_enabled_all_six=True)
        def campaign(spec,config,directory):
            self.assertEqual(spec['quality']['mode'],mode)
            self.assertEqual(config,dict(port=12345));self.assertEqual(directory,root)
            events.append(mode)
            if model_error:raise RuntimeError('original campaign failure')
            return result
        with patch.object(worker,'ServerSamples',Sampler),patch.object(worker,'cache_readout',cache),patch.object(
                worker.original,'campaign',campaign),patch.object(worker.prospective,'campaign',campaign),patch.object(
                worker.time,'monotonic',side_effect=[0,16]):
            if cache_error:
                with self.assertRaisesRegex(ValueError,'APC absent'):
                    worker.observe(dict(quality=dict(mode=mode)),dict(port=12345),root)
                self.assertEqual(events,['start','cache','close'])
            elif model_error:
                with self.assertRaisesRegex(RuntimeError,'original campaign failure'):
                    worker.observe(dict(quality=dict(mode=mode)),dict(port=12345),root)
                self.assertEqual(events,['start','cache',mode,'close'])
            else:
                self.assertIs(worker.observe(dict(quality=dict(mode=mode)),dict(port=12345),root),result)
                self.assertEqual(events,['start','cache',mode,'close','cache'])
                self.assertTrue((root/'performance/quality_prefix_cache_readout.json').exists())

    def test_both_original_campaigns_return_exact_original_result(self):
        for mode in ('reference','candidate'):
            with tempfile.TemporaryDirectory() as temporary:self.invoke(Path(temporary),mode)

    def test_missing_or_disabled_APC_fails_before_model_and_closes_sampler(self):
        with tempfile.TemporaryDirectory() as temporary:self.invoke(Path(temporary),'candidate',cache_error=True)

    def test_original_generation_failure_is_preserved_and_sampler_closed(self):
        with tempfile.TemporaryDirectory() as temporary:self.invoke(Path(temporary),'candidate',model_error=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True)
    temporary=args.output/'fixtures';temporary.mkdir();tempfile.tempdir=str(temporary)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Observation))
    (args.output/'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        errors=len(result.errors),failures=len(result.failures),GPU_initialized=False),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
