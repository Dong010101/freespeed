"""Frozen speed-limit grid and explicit OSC input-bound intervention."""
import numpy as np

from freespeed.libero_main import NativeControllerBox
from pts.core import PTSConfig, PTSEngine


def speed_conditions():
    result = []
    for group, limit in [('native', 1.), ('wide', 4.)]:
        rows = [('reference', 1., 'stochastic_10_step', 'reference_1x'),
                ('reference', 1., 'zero_noise_one_step', 'one_step_1x')]
        rows += [('freespeed', r, 'stochastic_10_step', f'freespeed_{r:g}x') for r in (1.5, 2., 3., 4.)]
        for decoder, label in [('stochastic_10_step', 'pts_k'), ('zero_noise_one_step', 'pts')]:
            rows += [('pts', r, decoder, f'{label}_{r:g}x') for r in (1.5, 2., 2.5, 3.)]
        for method, rate, decoder, name in rows:
            result.append(dict(name=f'{group}__{name}', method=method, rate=rate, decoder=decoder,
                               controller_group=group, input_limit=limit,
                               reference=f'{group}__reference_1x',
                               matched_reference=f'{group}__' + ('one_step_1x' if decoder == 'zero_noise_one_step' else 'reference_1x')))
    return result


def configure_controller(controller, limit):
    """Preserve the action-to-increment slope; never leave a stale scale cache."""
    if limit not in (1., 4.):
        raise ValueError('unregistered controller input limit')
    if not hasattr(controller, '_speed_limit_original'):
        if not (np.all(controller.input_min == -1) and np.all(controller.input_max == 1)):
            raise ValueError('expected original OSC bounds before intervention')
        controller._speed_limit_original = {
            key: np.array(getattr(controller, key), copy=True)
            for key in ('input_min', 'input_max', 'output_min', 'output_max', 'kp', 'kd', 'actuator_min', 'actuator_max')}
    original = controller._speed_limit_original
    # A full roundtrip restores identical settings even if called repeatedly.
    for key in ('input_min', 'input_max', 'output_min', 'output_max'):
        setattr(controller, key, original[key] * limit)
    for key in ('action_scale', 'action_input_transform', 'action_output_transform'):
        setattr(controller, key, None)
    for key in ('kp', 'kd', 'actuator_min', 'actuator_max'):
        np.testing.assert_array_equal(getattr(controller, key), original[key])
    expected = (original['output_max'] - original['output_min']) / 2
    for action in (np.zeros(6), np.ones(6), -np.ones(6), np.linspace(-1, 1, 6)):
        np.testing.assert_array_equal(controller.scale_action(action), action * expected)
    return {**{key: np.asarray(getattr(controller, key)).tolist() for key in original},
            'input_limit': limit, 'unit_scale': np.asarray(controller.action_scale).tolist(),
            'unit_mapping_verified': True}


class InputControllerBox(NativeControllerBox):
    def __init__(self, limit):
        super().__init__((limit,) * 3, (limit,) * 3)
        object.__setattr__(self, 'input_limit', limit)

    def connected_feasible(self, path, p, rate):
        # Invoke the translation box, then test every rotation knot at this limit.
        from pts.core import ActuatorBox
        return ActuatorBox.connected_feasible(self, path, p, rate) and all(
            np.max(np.abs(path.delta(p, end)[3:])) <= self.input_limit + 1e-10
            for end in path.breakpoints(p + min(1., rate), p + rate))


def speed_pts_engine(rate, limit):
    return PTSEngine(PTSConfig(replan_steps=8, rate_cap=rate, latency_steps=0,
                              gripper_min_steps=2, gripper_max_steps=12,
                              gripper_speed_threshold=0.02),
                     InputControllerBox(limit), initial_gripper=-1.)


def pts_constraints(engine, command):
    """Report concurrent constraints, including bounds hidden by a gripper flag."""
    remaining = engine.path.horizon - command.start
    rate = min(engine.config.rate_cap, command.feasibility_cap, remaining)
    next_rate = command.rate + engine.config.rate_grid
    return {'reason': command.reason, 'gripper': command.gripper_window,
            'actuator': next_rate <= min(engine.config.rate_cap, remaining) + 1e-9 and
                        not engine.box.connected_feasible(engine.path, command.start, next_rate),
            'latency': command.feasibility_cap < engine.config.rate_cap,
            'tail': remaining < engine.config.rate_cap,
            'at_cap': abs(command.rate - engine.config.rate_cap) < 1e-9,
            'unrestricted_cap': rate}


def tracking_snapshot(env):
    robot = env.robots[0]
    c = robot.controller
    site = env.sim.model.site_name2id(c.eef_name)
    pos = np.array(env.sim.data.site_xpos[site], copy=True)
    ori = np.array(env.sim.data.site_xmat[site].reshape(3, 3), copy=True)
    goal_pos, goal_ori = np.array(c.goal_pos, copy=True), np.array(c.goal_ori, copy=True)
    angle = np.arccos(np.clip((np.trace(goal_ori @ ori.T) - 1) / 2, -1, 1))
    actuators = robot._ref_joint_actuator_indexes
    return dict(eef_pos=pos, eef_ori=ori, goal_pos=goal_pos, goal_ori=goal_ori,
                position_error=np.linalg.norm(goal_pos - pos), rotation_error=angle,
                applied_ctrl=np.array(env.sim.data.ctrl[actuators], copy=True),
                qpos=np.array(env.sim.data.qpos[robot._ref_joint_pos_indexes], copy=True))
