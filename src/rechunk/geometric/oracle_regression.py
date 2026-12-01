"""Independent native-coordinate pendulum lift, used only for numerical verification."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from rechunk.artifacts import write_json

from .data import pendulum_step


def _derivatives(histories, actions):
    """Propagate the analytical native Jacobians, independently of torch or the teacher."""
    states = histories.copy()
    n, horizon = actions.shape
    dh = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    du = np.zeros((n, 3, horizon))
    for j in range(horizon):
        prev, theta, _ = states.T
        local = np.zeros((n, 3, 3))
        local[:, 0, 1] = 1.0
        local[:, 1, 0] = -0.985
        local[:, 1, 1] = 1.985 + 0.0981 * np.cos(theta)
        dh, du = local @ dh, local @ du
        du[:, :, j] += [0.0, 0.01, 1.0]
        command = actions[:, j]
        next_theta = theta + 0.985 * (theta - prev) + 0.01 * (9.81 * np.sin(theta) + command)
        states = np.column_stack((theta, next_theta, command))
    return states, dh, du


def golden():
    cases, histories, prefixes, seeds, biases, recorded = [], [], [], [], [], []
    for initial in np.linspace(0.35, 0.45, 11):
        for kp, kd in ((4, 4), (6, 5)):
            states, actions = [np.array([initial, 0.0])], []
            for _ in range(20):
                theta, omega = states[-1]
                command = np.clip(
                    -9.81 * np.sin(theta) + 0.15 * omega - kp * theta - kd * omega, -8, 8
                )
                actions.append(command)
                states.append(pendulum_step(states[-1], command))
            for t in (4, 8, 12):
                for bias in (-0.5, 0.5):
                    cases.append((initial, kp, kd, t, bias))
                    histories.append([states[t - 1][0], states[t][0], actions[t - 1]])
                    prefixes.append(actions[t : t + 4])
                    seeds.append(actions[t + 4 : t + 8])
                    biases.append([bias] * 4)
                    recorded.append(states[t + 4])
    h, p, u, dp = map(np.array, (histories, prefixes, seeds, biases))
    ref_h = _derivatives(h, p)[0]
    target = _derivatives(ref_h, u)[0]

    def field(s, flat_u):
        x, _, prefix_jac = _derivatives(h, p + s * dp)
        _, a, d = _derivatives(x, flat_u.reshape(-1, 4))
        v = a @ prefix_jac @ dp[:, :, None]
        return (-(np.linalg.pinv(d) @ v)).ravel()

    result = solve_ivp(field, (0, 1), u.ravel(), rtol=1e-9, atol=1e-10, max_step=0.05)
    if not result.success:
        raise RuntimeError(result.message)
    query = _derivatives(h, p + dp)[0]
    corrected = result.y[:, -1].reshape(-1, 4)
    endpoint = _derivatives(query, corrected)[0]
    unchanged = _derivatives(query, u)[0]
    rows = []
    for i, (initial, kp, kd, t, bias) in enumerate(cases):
        rows.append(
            dict(
                initial_angle=initial,
                kp=kp,
                kd=kd,
                t=t,
                bias=bias,
                query_state=[query[i, 1], (query[i, 1] - query[i, 0]) / 0.1],
                recorded_state=recorded[i],
                corrected=corrected[i],
                endpoint=endpoint[i],
                reference_endpoint=target[i],
                unchanged_endpoint=unchanged[i],
                max_endpoint_residual=float(np.abs(endpoint[i] - target[i]).max()),
            )
        )
    return dict(
        purpose="native-coordinate independent verification only",
        cases=rows,
        count=len(cases),
        max_sampled_abs_torque=float(np.abs(result.y).max()),
        max_endpoint_residual=float(np.max(np.abs(endpoint - target))),
        min_last_three_minor=float(
            np.linalg.det(_derivatives(query, corrected)[2][:, :, -3:]).min()
        ),
        solver="SciPy RK45 + native analytical Jacobian weighted least norm R=I",
        rtol=1e-9,
        atol=1e-10,
        max_parameter_step=0.05,
        sampled_s=result.t.tolist(),
        derivative_evaluations=result.nfev,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    data = golden()
    path = write_json(parser.parse_args().out, data)
    print(
        f"{data['count']} oracle cases, max |u|={data['max_sampled_abs_torque']:.11f}, "
        f"max endpoint error={data['max_endpoint_residual']:.3g}: {path}"
    )
