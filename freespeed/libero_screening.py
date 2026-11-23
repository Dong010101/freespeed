"""Small controlled compute/latency/motion screening; no online ground truth."""
import numpy as np
from freespeed.libero_speed_limits import InputControllerBox
from pts.libero_timing import PaperExecutor


def screening_conditions():
    return [dict(name=f'n{n}_d{delay}_r{rate:g}', method='pts', decoder=f'stochastic_{n}_step',
                 num_steps=n, rate=rate, latency_steps=delay, execution_mode='async',
                 controller_group='native', input_limit=1.)
            for n, delay in ((10, 3), (2, 3), (2, 1)) for rate in (1., 2.5)]


class ScreeningExecutor(PaperExecutor):
    def __init__(self, condition):
        super().__init__(condition)
        self.engine.box = InputControllerBox(1.)
        self.active_observation_step = None

    def step(self, observation, predict, gripper_speed):
        action, detail, request, accepted, raw = super().step(observation, predict, gripper_speed)
        if accepted is not None:
            self.active_observation_step = accepted['observation_step']
        detail['observation_age_steps'] = (None if self.active_observation_step is None else
                                          detail['control_step'] - self.active_observation_step)
        detail['at_cap'] = abs(detail['rate'] - self.condition['rate']) < 1e-9
        if np.max(np.abs(action[:6])) > 1. + 1e-8:
            raise ValueError('native action bound exceeded')
        return action, detail, request, accepted, raw


class DiagnosticRecorder:
    """Evaluation-only goal truth, rigid body poses, joints, and sampled contacts.

    Contacts are sampled after each control interval, not at every physics tick.
    They are not calibrated force measurements or automatic grasp labels.
    """
    def __init__(self, env):
        self.env = env
        domain = env.env
        self.goals = domain.parsed_problem['goal_state']
        self.names = sorted(domain.obj_body_id)
        self.ids = [domain.obj_body_id[n] for n in self.names]
        self.samples = []
        self.contacts = []
        self.offsets = [0]
        self.sample()

    def sample(self):
        sim = self.env.sim
        goal = [bool(self.env.env._eval_predicate(g)) for g in self.goals]
        assert all(goal) == bool(self.env.check_success())
        self.samples.append(dict(body_pos=sim.data.body_xpos[self.ids].copy(),
                                 body_quat=sim.data.body_xquat[self.ids].copy(),
                                 goal_truth=np.asarray(goal, dtype=bool),
                                 qpos=sim.data.qpos.copy(), qvel=sim.data.qvel.copy()))
        pairs = sorted({tuple(sorted((int(c.geom1), int(c.geom2))))
                        for c in sim.data.contact[:sim.data.ncon] if c.dist <= 0})
        self.contacts.extend(pairs)
        self.offsets.append(len(self.contacts))

    def save(self, directory):
        from freespeed.libero_main import atomic_json
        np.savez_compressed(directory / 'diagnostics.npz',
                            **{k: np.asarray([r[k] for r in self.samples]) for k in self.samples[0]},
                            contact_pairs=np.asarray(self.contacts, dtype=np.int32).reshape(-1, 2),
                            contact_offsets=np.asarray(self.offsets))
        model = self.env.sim.model
        atomic_json(directory / 'diagnostics_schema.json', dict(
            sample_alignment='sample 0 before first action, sample i+1 after action i',
            body_names=self.names, body_ids=self.ids, goals=self.goals,
            geom_names=[model.geom_id2name(i) for i in range(model.ngeom)],
            geom_body_ids=model.geom_bodyid.tolist(),
            robot_contact_geoms=self.env.robots[0].robot_model.contact_geoms,
            gripper_contact_geoms=self.env.robots[0].gripper.contact_geoms,
            contact_sampling='last physics state of each 50 ms control interval; may miss transient contacts',
            use='evaluation only; no ground truth passed to inference or execution scheduler'))
