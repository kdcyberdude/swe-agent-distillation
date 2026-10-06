from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_recomputed_serial_update_v11 as baseline
import qat_length_bucket_schedule_v1 as candidate


def group():
    return [baseline.old.resum.Rollout('task',str(i),'base','qat','quantized',
        'capture','a'*64,float(i != 2),'grader:actual',tuple(
            baseline.old.resum.Segment(tuple([0]+[1+i%3]*length),
                tuple([False]+[True]*length),tuple([None]+[-1.5]*length),j//2)
            for j,length in enumerate(lengths)))
        for i,lengths in enumerate(((19,3,8),(4,16),(9,2),(12,5),(7,18),(6,11)))]


class LengthBucketTests(unittest.TestCase):
    def test_exact_coverage_advantages_padding_and_lower_round_maxima(self):
        rollouts = group()
        advantages = baseline.old.resum.rollout_advantages(rollouts)
        rows = [candidate.parallel_segment_schedule(rollouts,advantages,rank=r,world_size=6) for r in range(6)]
        self.assertEqual([len(row) for row in rows],[3]*6)
        expected = {id(s):(r,advantages[(r.task_id,r.rollout_id)]) for r in rollouts for s in r.segments}
        observed = []
        for row in rows:
            for rollout,segment,advantage,real in row:
                if real:
                    self.assertIs(rollout,expected[id(segment)][0])
                    self.assertEqual(advantage,expected[id(segment)][1])
                    observed.append(id(segment))
                else:
                    self.assertEqual(len(segment.input_ids),2)
                    self.assertEqual(advantage,0.)
        self.assertEqual(set(observed),set(expected))
        self.assertEqual(len(observed),len(expected))
        original = [baseline.parallel_segment_schedule(rollouts,advantages,rank=r,world_size=6) for r in range(6)]
        cost = lambda schedules: sum(max(len(row[t][1].input_ids) for row in schedules) for t in range(3))
        self.assertLess(cost(rows),cost(original))

    def test_actual_episode_normalization_and_averaged_gradient_preserved(self):
        torch.set_num_threads(2)
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.theta = torch.nn.Parameter(torch.tensor(.01))
                self.lm_head = torch.nn.Linear(2,4,bias=False)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.tensor([[.2,-.1],[.1,.4],[-.3,.2],[.4,.1]]))
                self.lm_head.weight.requires_grad_(False)
                self.config = SimpleNamespace(final_logit_softcapping=None)
            def forward(self,ids):
                return torch.stack((ids.float()*self.theta,torch.ones_like(ids)*self.theta),dim=-1)
        rollouts = group()
        advantages = baseline.old.resum.rollout_advantages(rollouts)
        reference = Toy()
        loss = sum(baseline.old.episode_segment_loss(reference,r,s,
            advantages[(r.task_id,r.rollout_id)],'cpu') for r in rollouts for s in r.segments)
        loss.backward()
        gradients,values = [],[]
        for rank in range(6):
            policy = Toy()
            for r,s,advantage,real in candidate.parallel_segment_schedule(rollouts,advantages,rank=rank,world_size=6):
                value = baseline.backward_segment(policy,r,s,advantage,'cpu')
                if real:values.append(value)
            gradients.append(policy.theta.grad)
        torch.testing.assert_close(sum(gradients)/6,reference.theta.grad,rtol=2e-6,atol=2e-7)
        self.assertAlmostEqual(sum(values),loss.item(),places=6)
        self.assertGreater(abs(reference.theta.grad.item()),1e-6)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
