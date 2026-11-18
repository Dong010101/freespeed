"""In-process wrapper for an OpenPI policy or another infer(obs) client.

The corresponding executor must respect the returned variable chunk length.
Wrapping an unchanged fixed-frequency asynchronous runner is not equivalent.
"""

from .core import FreeSpeed
from .pose import process_absolute, validate_state


class FreeSpeedPolicy:
    def __init__(self, policy, *, config=None, rate=1.0, method="freespeed",
                 state_key="observation/state"):
        self.policy = policy
        self.processor = FreeSpeed(config)
        self.rate = rate  # float, or callable evaluated once at each replan
        self.method = method
        self.state_key = state_key

    def infer(self, observation):
        state = validate_state(observation[self.state_key]).copy()
        rate = self.rate() if callable(self.rate) else self.rate
        response = dict(self.policy.infer(observation))
        actions, result = process_absolute(
            self.processor, response["actions"], state, rate, method=self.method,
        )
        response["actions"] = actions
        response["freespeed"] = result.metadata()
        return response

    def reset(self):
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()
