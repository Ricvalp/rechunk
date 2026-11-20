"""The fixed-goal inertial toy. The expert is used only by initial collection."""

from rechunk.accounting import counted_step
import numpy as np
from PIL import Image, ImageDraw

from rechunk.data.core import project

DT, DAMPING, RADIUS, OBSTACLE = 0.1, 0.6, 0.035, 0.25
GOAL = np.array([1.1, 0.0])


def segment_clearance(p, q):
    v = q - p
    fraction = np.clip(-p.dot(v) / max(v.dot(v), 1e-16), 0.0, 1.0)
    return float(np.linalg.norm(p + fraction * v) - OBSTACLE - RADIUS)


class Toy:
    max_steps = 100

    def __init__(self, task, seed):
        self.task = task
        self.reset(seed)

    def reset(self, seed):
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        p = self.rng.uniform([-1.20, -0.09], [-1.0, 0.09])
        v = self.rng.uniform([-0.06, -0.06], [0.09, 0.06])
        return self.reset_to(np.r_[p, v])

    def reset_to(self, obs):
        self.state = np.array(obs, dtype=np.float64, copy=True)
        if self.state.shape != (4,):
            raise ValueError("toy reset requires px,py,vx,vy")
        self.steps = self.hold = 0
        self.done = False
        return self.state.copy()

    def project(self, action):
        return project(self.task, action)

    @counted_step
    def step(self, action):
        if self.done:
            raise RuntimeError("stepping after a terminal observation is forbidden")
        a = self.project(np.asarray(action, dtype=np.float64))
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError("invalid command")
        p, v = self.state[:2], self.state[2:]
        w = (1 - DAMPING * DT) * v + DT * a
        q = p + DT * w
        clearance = segment_clearance(p, q)
        outside = np.any(np.abs(q) + RADIUS > [1.5, 1.0])
        err = float(np.linalg.norm(q - GOAL))
        speed = float(np.linalg.norm(w))
        self.hold = self.hold + 1 if err <= 0.08 and speed <= 0.10 else 0
        self.steps += 1
        reason = (
            "collision"
            if clearance <= 0
            else "workspace"
            if outside
            else "success"
            if self.hold >= 5
            else "timeout"
            if self.steps >= self.max_steps
            else None
        )
        self.state = np.r_[q, w]
        self.done = reason is not None
        info = {
            "clearance": clearance,
            "goal_error": err,
            "speed": speed,
            "success": reason == "success",
            "termination": reason,
            "issued_action": a.copy(),
            "hold_count": self.hold,
        }
        return self.state.copy(), float(info["success"]), self.done, info

    def diagnostics(self):
        return {"velocity": self.diagnostic_velocity(), "steps": self.steps}

    def diagnostic_velocity(self):
        return self.state[2:].copy()

    def render(self):
        w, h = 360, 240
        im = Image.new("RGB", (w, h), "white")
        g = ImageDraw.Draw(im)

        def disk(point, radius, fill):
            x, y = (point[0] + 1.5) * 120, (1 - point[1]) * 120
            r = 120 * radius
            g.ellipse((x - r, y - r, x + r, y + r), fill=fill)

        disk((0, 0), OBSTACLE, "#4a5157")
        disk(GOAL, 0.08, "#83bd8b")
        disk(self.state[:2], RADIUS, "#34568b")
        return np.asarray(im)

    def close(self):
        pass


def demo(task, seed, direction):
    """Target cubic Hermite position plus a quartic lateral arc, discrete inverse tracking."""
    env = Toy(task, seed)
    initial = env.state.copy()
    duration = int(env.rng.integers(40, 57))
    height = float(env.rng.uniform(0.39, 0.65)) * direction
    states, actions = [], []
    for t in range(env.max_steps):
        s = min(1.0, (t + 1) / duration)
        mix = s * s * (3 - 2 * s)
        tangent = s * (1 - s) ** 2 * duration * DT
        p = (1 - mix) * initial[:2] + mix * GOAL + tangent * initial[2:]
        p[1] += height * 16 * (s * (1 - s)) ** 2
        next_v = (p - env.state[:2]) / DT
        u = (next_v - (1 - DAMPING * DT) * env.state[2:]) / DT
        if np.linalg.norm(u) > 2.5 + 1e-10:
            return None, {
                "seed": seed,
                "reason": "acceleration limit",
                "requested_norm": float(np.linalg.norm(u)),
            }
        states.append(env.state.copy())
        new, _, done, info = env.step(u)
        actions.append(info["issued_action"])
        if done:
            break
    record = {
        "seed": seed,
        "route": "upper" if direction > 0 else "lower",
        "duration": duration,
        "signed_arc_height": height,
        "terminal_state": new.tolist(),
        "reason": info["termination"],
    }
    if not info["success"] or np.linalg.norm(new[:2] - GOAL) > 1e-10 or info["speed"] > 1e-10:
        record["reason"] = "did not stop exactly at goal"
        return None, record
    return (np.stack(states), np.stack(actions)), record
