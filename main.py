import argparse
import os
import sys
import numpy as np

from problem import CutestProblem, LogisticRegression
from solver import Solver
from utils import find_stationary_point, generate_constraints_list, random_initial_point
from config import (
    CUTEST_CONSTRAINTS, GRAD_TOL, LR_CONSTRAINTS, LR_PROBLEMS, MAX_ITERS,
)


parser = argparse.ArgumentParser(
    prog='main',
    description='Run FCS on a CUTEst or logistic-regression problem.',
)
parser.add_argument(
    '--problem',
    help='Problem name: a CUTEst problem or a dataset in config.LR_PROBLEMS.',
    type=str,
    required=True,
)
parser.add_argument(
    '--seed',
    help='Random seed for initialization; required for logistic-regression constraints.',
    type=int,
    default=None,
)
parser.add_argument(
    '--constraint',
    help='Constraint (default: Box). CUTEst supports Box; logistic regression supports L1, Ell or Com.',
    type=str,
    default='Box',
)
args = parser.parse_args(sys.argv[1:])

is_lr_problem = args.problem in LR_PROBLEMS

if is_lr_problem and args.constraint not in LR_CONSTRAINTS:
    parser.error(
        'Logistic-regression problems support only these constraints: {}'.format(
            ', '.join(LR_CONSTRAINTS)
        )
    )

if not is_lr_problem and args.constraint not in CUTEST_CONSTRAINTS:
    parser.error(
        'CUTEst problems support only these constraints: {}'.format(
            ', '.join(CUTEST_CONSTRAINTS)
        )
    )

if args.constraint in {'L1', 'Ell', 'Com'} and args.seed is None:
    parser.error('--seed is required when using the {} constraint'.format(args.constraint))

if is_lr_problem:
    dataset_path = os.path.join('lr_problems', args.problem, args.problem + '.mat')
    if not os.path.isfile(dataset_path):
        parser.error(
            'Logistic-regression dataset not found at {}. Download it from '
            'https://github.com/DiegoScuppa/PGMM/tree/main/ball_constraints/problems'.format(
                dataset_path
            )
        )
    P = LogisticRegression(args.problem)
else:
    P = CutestProblem(args.problem)

default_x0 = np.copy(P.x0)

if args.seed is None:
    algorithm_x0 = default_x0
else:
    rng = np.random.default_rng(args.seed)
    P.x0 = random_initial_point(P, rng, center=default_x0)
    P.x_star, _ = find_stationary_point(P)
    algorithm_x0 = random_initial_point(P, rng, center=default_x0)

for constraint in generate_constraints_list(P, [args.constraint]):
    P.constraint = constraint
    P.x0 = np.copy(algorithm_x0)

    print('{} - Seed: {} - Size: {} - Constraint: {}'.format(
        args.problem, args.seed, P.n, constraint['name']
    ))
    
    S = Solver(P, max_iters=MAX_ITERS[constraint['name'].split('_')[0]], grad_tol=GRAD_TOL)
    S.test_problem()    
