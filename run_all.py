import os
from joblib import Parallel, delayed

from utils import test_prob
from config import (
    LOG_FILE_NAME, PARALLEL, PROBLEMS, SEEDS,
    LR_PROBLEMS, LR_CONSTRAINTS, CUTEST_CONSTRAINTS,
)


os.makedirs('logs', exist_ok=True)

log_file = LOG_FILE_NAME + '.log'

run_specs = (
    [(p, None, c) for p in PROBLEMS for c in CUTEST_CONSTRAINTS]
    + [(p, s, c) for p in LR_PROBLEMS for c in LR_CONSTRAINTS for s in SEEDS]
)
run_files = [
    (problem, seed, constraint,
     '{}_{}_{}_seed{}.log'.format(LOG_FILE_NAME, problem, constraint, seed))
    for problem, seed, constraint in run_specs
]

if os.path.isfile(os.path.join('logs', log_file)):
    print('{} already exists: skipping the runs'.format(log_file))
else:
    if not PARALLEL:
        for problem, seed, constraint, filename in run_files:
            test_prob(problem, seed, constraint, filename)
    else:
        Parallel(n_jobs=-1)(
            delayed(test_prob)(problem, seed, constraint, filename)
            for problem, seed, constraint, filename in run_files
        )

    with open(os.path.join('logs', log_file), 'w') as log_file_inst:
        for _, _, _, filename in run_files:
            with open(os.path.join('logs', filename), 'r') as run_log:
                log_file_inst.write(run_log.read())

    for _, _, _, filename in run_files:
        os.remove(os.path.join('logs', filename))
