import os
import subprocess
import sys
import numpy as np
from scipy.optimize import minimize

from config import (
    COMPLEX_HALFSPACES_PER_DIM, COMPLEX_MAX_HALFSPACES,
    COMPLEX_CONSTRAINT_SEED,
)


def test_prob(p, seed, constraint, log_prob_file):
    cmd = [sys.executable, 'main.py', '--problem', p, '--constraint', constraint]
    if seed is not None:
        cmd += ['--seed', str(seed)]
    with open(os.path.join('logs', log_prob_file), 'w') as log_file:
        subprocess.run(cmd, stdout=log_file, check=True)


def random_initial_point(P, rng, center=None):

    if center is None:
        center = np.asarray(P.x0, dtype=float)
    else:
        center = np.asarray(center, dtype=float)

    lower = np.broadcast_to(np.asarray(P.lb, dtype=float), center.shape)
    upper = np.broadcast_to(np.asarray(P.ub, dtype=float), center.shape)
    if np.any(lower > upper):
        raise ValueError('Problem lower bounds must not exceed upper bounds')

    point = np.empty_like(center)
    finite_lower = np.isfinite(lower)
    finite_upper = np.isfinite(upper)
    bounded = finite_lower & finite_upper
    lower_only = finite_lower & ~finite_upper
    upper_only = ~finite_lower & finite_upper
    unbounded = ~finite_lower & ~finite_upper

    point[bounded] = rng.uniform(lower[bounded], upper[bounded])
    if np.any(lower_only):
        scale = np.maximum(1.0, np.abs(center[lower_only] - lower[lower_only]))
        point[lower_only] = lower[lower_only] + rng.exponential(scale=scale)
    if np.any(upper_only):
        scale = np.maximum(1.0, np.abs(center[upper_only] - upper[upper_only]))
        point[upper_only] = upper[upper_only] - rng.exponential(scale=scale)
    if np.any(unbounded):
        scale = np.maximum(1.0, np.abs(center[unbounded]))
        point[unbounded] = center[unbounded] + rng.normal(size=np.count_nonzero(unbounded)) * scale

    return point

def find_stationary_point(P):
    res = minimize(P.f, P.x0, method='L-BFGS-B', jac=P.g, bounds=[(P.lb[i], P.ub[i]) for i in range(len(P.lb))])
    if res.success:
        return res.x, res.fun
    else:
        raise ValueError('Failed to find stationary point: {}'.format(res.message))

def generate_constraints_list(P, constraints):

    n = P.n
    
    constraints_list = []
    
    for c in constraints:

        if c == 'L1':

            if np.linalg.norm(P.x_star) == 0:
                raise ValueError('x_star at the origin cannot be excluded by a constraint centered at the origin')

            center = np.zeros(n)

            radius = 0.5 * np.linalg.norm(P.x_star, 1)

            constraints_list.append({'name': c, 'params': {'c': center, 'R': radius}})

        elif c == 'Ell':
            
            if np.linalg.norm(P.x_star) == 0:
                raise ValueError('x_star at the origin cannot be excluded by a constraint centered at the origin')
            
            center = np.zeros(n)

            p_mat = np.diag(1.0 / np.linspace(1.0, 4.0, n)**2)

            radius = 0.5 * np.sqrt(P.x_star @ p_mat @ P.x_star)

            constraints_list.append({'name': c, 'params': {'c': center, 'P': p_mat, 'R': radius}})

        elif c == 'Com':

            if n < 2:
                raise ValueError('The complex constraint requires at least two variables')
            
            star_norm = np.linalg.norm(P.x_star)
            if star_norm == 0:
                raise ValueError('x_star at the origin cannot be excluded by a constraint centered at the origin')
            
            cc = np.zeros(n)

            radius = 0.5 * star_norm

            bound = radius * n**-0.25
            lb = -bound * np.ones(n)
            ub = bound * np.ones(n)

            h = 0.9 * radius

            sphere_direction = -np.where(P.x_star >= 0, 1.0, -1.0) / np.sqrt(n)

            num_halfspaces = min(COMPLEX_HALFSPACES_PER_DIM * n, COMPLEX_MAX_HALFSPACES)
            if num_halfspaces < 1:
                raise ValueError('The complex constraint needs at least one halfspace')
            rng = np.random.default_rng(COMPLEX_CONSTRAINT_SEED)
            directions = []
            seen = set()

            star_direction = P.x_star / star_norm
            if np.max(np.abs(h * star_direction)) < bound:
                directions.append(star_direction)
                seen.add(star_direction.tobytes())

            while len(directions) < num_halfspaces:
                direction = rng.normal(size=n)
                direction /= np.linalg.norm(direction)
                if direction @ sphere_direction > 0:
                    direction = -direction

                key = direction.tobytes()
                if np.max(np.abs(h * direction)) < bound and key not in seen:
                    directions.append(direction)
                    seen.add(key)

            w = np.asarray(directions)
            hc = np.full(num_halfspaces, h)

            constraints_list.append({'name': c, 'params': {'cc': cc, 'R': radius, 'w': w, 'hc': hc, 'lb': lb, 'ub': ub}})

        elif c == 'Box':
            constraints_list.append({'name': c, 'params': {'lb': np.copy(P.lb), 'ub': np.copy(P.ub)}})

        else:
            raise NotImplementedError('Constraint {} not implemented'.format(c))
        
    return constraints_list


def getBezierCurvePoint(P0, P1, P2, t):
    if t == 1:
        return np.copy(P2)
    else:
        return (1-t)**2 * P0 + 2 * (1-t) * t * P1 + t**2 * P2
