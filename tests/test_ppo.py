import unittest
from types import SimpleNamespace

import torch

from net import ActorCritic
from ppo import clipped_policy_loss
from rollout import compute_gae


class AlgorithmTests(unittest.TestCase):
    def test_clipping_depends_on_advantage_sign(self):
        logp = torch.tensor([1.5, 0.5, 0.5, 1.5]).log().requires_grad_()
        advantage = torch.tensor([1.0, 1.0, -1.0, -1.0])
        loss = clipped_policy_loss(logp, torch.zeros_like(logp), advantage)
        loss.backward()
        torch.testing.assert_close(logp.grad, torch.tensor([0.0, -0.125, 0.0, 0.375]))

    def test_gae_termination_truncation_and_continuation(self):
        # The truncated transition bootstraps but must not absorb the next episode.
        batch = SimpleNamespace(
            rewards=torch.tensor([[-15.0, 0.0, 0.0], [50.0, 50.0, 50.0]]),
            values=torch.tensor([[0.4, 0.4, 0.4], [0.5, 0.5, 0.5]]),
            next_values=torch.tensor([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]]),
            terminated=torch.tensor([[True, False, False], [True, True, True]]),
            truncated=torch.tensor([[False, True, False], [False, False, False]]),
        )
        advantages, targets = compute_gae(batch)
        torch.testing.assert_close(advantages[0], torch.tensor([-0.7, 0.095, 0.56525]))
        torch.testing.assert_close(targets[1], torch.ones(3))

    @torch.inference_mode()
    def test_actor_critic_rescores_actions(self):
        model = ActorCritic(5).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 656502)
        obs = torch.zeros((2, 4, 84, 84), dtype=torch.uint8)
        logits, values = model(obs)
        self.assertEqual(logits.shape, (2, 5))
        self.assertEqual(values.shape, (2,))
        actions, logp, entropy, estimates = model.get_action_and_value(obs, torch.tensor([0, 4]))
        torch.testing.assert_close(logp, logits.log_softmax(1)[torch.arange(2), actions])
        torch.testing.assert_close(estimates, values)
        self.assertTrue(torch.isfinite(entropy).all())


if __name__ == "__main__":
    unittest.main()
