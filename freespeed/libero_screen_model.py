"""Identical seeded Gaussian input noise for N=2 and N=10 decoding."""
import hashlib
import numpy as np
import torch
from pts.lerobot_libero import LeRobotLibero


class ScreeningModel(LeRobotLibero):
    @torch.inference_mode()
    def predict(self, observation, decoder, session):
        steps = {'stochastic_10_step': 10, 'stochastic_2_step': 2}[decoder]
        batch = self.preprocess(observation)
        noise = torch.randn((1, 50, 32), device=self.device, generator=self.generators[session])
        if not hasattr(self, 'noise_hashes'):
            self.noise_hashes = {}
        self.noise_hashes[session] = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
        actions = self.policy.predict_action_chunk(batch, noise=noise, num_steps=steps)
        result = self.post(actions)[0].detach().float().cpu().numpy()
        if result.shape != (50, 7) or not np.isfinite(result).all():
            raise ValueError('invalid policy prediction')
        return result
