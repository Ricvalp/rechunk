"""Wrapper around original Push-T physics. Hidden velocities are exposed for branch audits only."""

from rechunk.accounting import counted_step
import numpy as np

from rechunk.data.core import project
from .original_pusht.pusht_env import PushTEnv, pymunk_to_shapely


class PushT:
    task = "pusht"
    max_steps = 300

    def __init__(self, seed):
        self.sim = PushTEnv(legacy=True, render_action=False, render_size=96, seed=seed)
        self.reset(seed)

    def reset(self, seed):
        self.seed = int(seed)
        self.sim.seed(self.seed)
        self.sim.reset_to_state = None
        self.sim.legacy = True
        self.state = self.sim.reset()
        self.steps, self.done = 0, False
        return self.state.copy()

    def reset_to(self, obs):
        """Candidate initial-pose reconstruction only. Never use for a mid-episode branch."""
        # Recorded pose is the POST legacy-assignment geometric origin. Angle then
        # position avoids applying the collection's CoG shift a second time.
        self.sim.reset_to_state = np.asarray(obs, dtype=np.float64)
        self.sim.legacy = False
        self.state = self.sim.reset()
        self.steps, self.done = 0, False
        return self.state.copy()

    @counted_step
    def step(self, action):
        if self.done:
            raise RuntimeError("stepping after a terminal observation is forbidden")
        a = project(self.task, np.asarray(action, dtype=np.float64))
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError("invalid Push-T command")
        self.state, reward, success, info = self.sim.step(a)
        self.steps += 1
        self.done = bool(success) or self.steps >= self.max_steps
        coverage = reward * self.sim.success_threshold
        if success:
            goal = self.sim._get_goal_pose_body(self.sim.goal_pose)
            polygon = pymunk_to_shapely(goal, self.sim.block.shapes)
            actual = pymunk_to_shapely(self.sim.block, self.sim.block.shapes)
            coverage = actual.intersection(polygon).area / polygon.area
        info.update(
            success=bool(success),
            coverage=float(coverage),
            issued_action=a.copy(),
            termination="success" if success else "timeout" if self.done else None,
        )
        return self.state.copy(), float(reward), self.done, info

    def project(self, a):
        return project(self.task, a)

    def diagnostics(self):
        return {"velocity": self.diagnostic_velocity(), "steps": self.steps}

    def diagnostic_velocity(self):
        return np.array(
            [*self.sim.agent.velocity, *self.sim.block.velocity, self.sim.block.angular_velocity]
        )

    def render(self):
        return self.sim.render("rgb_array")

    def close(self):
        self.sim.close()
