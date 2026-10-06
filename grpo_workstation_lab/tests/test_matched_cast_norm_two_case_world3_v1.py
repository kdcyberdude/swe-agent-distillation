import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_norm_two_case_world3_v1 as candidate


class TwoCaseChecks(unittest.TestCase):
    def test_inherited_source_preflight_and_exact0_13_allactions(self):
        self.assertIs(candidate._base_preflight.__code__,candidate.prior.preflight.__code__)
        snapshot=json.loads((LAB/'experiments/MATCHEDCASTEPISODE00CPU1/episode00_evidence_v1.json').read_text())
        manifest={'norm_arms':[n for n,_ in candidate.ARMS],'segment_indices':[0,13],
            'source_sha256':{str(Path(candidate.norm.__file__).relative_to(candidate.ROOT)):candidate.digest(candidate.norm.__file__)}}
        with patch.object(candidate,'_base_preflight',return_value=(manifest,snapshot,snapshot['cases'])):
            _,_,cases=candidate.preflight('unused')
        self.assertEqual([c['segment_index'] for c in cases],[0,13])
        self.assertEqual([len(c['generated']) for c in cases],[216,35])
        self.assertEqual(cases[1]['generated'][7],519)
        self.assertEqual(cases[1]['action_positions'][7],12116)
        self.assertEqual(cases[1]['server_scores'][7],-6.363884925842285)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
