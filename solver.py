import numpy as np
from time import time
from tabulate import tabulate

from utils import getBezierCurvePoint


class Solver:
    def __init__(self, 
                 problem, 
                 max_time=5*60, max_iters=50000, grad_tol=1e-5, diff_tol=1e-32,
                 gamma=1e-10, delta=0.5, min_step=1e-32, 
                 min_lambda=1e-30, max_lambda=1e30, sigma_1=0.1, sigma_2=0.9,
                 eta=-0.1, eta_dec_factor=0.95):
        
        self.problem = problem

        # Stopping conditions
        self.max_time = max_time
        self.max_iters = max_iters
        self.grad_tol = grad_tol 
        self.diff_tol = diff_tol
        
        # For Armijo-type line search
        self.gamma = gamma 
        self.delta = delta 
        self.min_step = min_step 

        # For Spectral Projected Gradient
        self.min_lambda = min_lambda
        self.max_lambda = max_lambda
        self.sigma_1 = sigma_1  
        self.sigma_2 = sigma_2

        # For FCS
        self.eta = eta
        self.eta_dec_factor = eta_dec_factor

        # Counters
        self.fevals = 0
        self.gevals = 0
        self.n_proj = 0

    def f(self, x):
        self.fevals +=1
        return self.problem.f(x)

    def f_g(self, x):
        self.fevals += 1
        self.gevals += 1
        return self.problem.f_g(x)

    def g(self, x):
        self.gevals += 1
        return self.problem.g(x)
    
    def test_problem(self):
        res_tab = []
        
        _, info = self.solve()
        res_tab.append(['FCS', info['time'], info['iters'], info['f'], info['diff_norm'], info['fevals'], info['gevals'], info['n_proj'], info['max_c']])
        
        table = tabulate(res_tab, headers=['Algorithm', 't', 'n_it', 'f_opt', 'diff_norm', 'fevals', 'gevals', 'nproj', 'max_c'], tablefmt='orgtbl')
        print(table)

    def solve(self):

        self.fevals = 0
        self.gevals = 0
        self.n_proj = 0

        tic = time()

        sol, info = self.solveFCS()
            
        info['fevals'] = self.fevals
        info['gevals'] = self.gevals
        info['n_proj'] = self.n_proj

        info['time'] = time()-tic

        return sol, info
    
    # SOLVER
    
    def solveFCS(self): 

        t_start = time()
        xk = self.project(self.problem.x0, np.zeros(self.problem.n), count=False)
        f, g = self.f_g(xk)

        gp = self.project(xk, -g, count=True) - xk
        diff_norm = np.linalg.norm(gp, ord=np.inf)
        if diff_norm > 0:
            val_lambda = min(self.max_lambda, max(self.min_lambda, 1.0 / diff_norm))
        else:
            val_lambda = 0.0

        n_iters = 0
        step_norm_sq = np.inf
        s = None
        eta = self.eta 

        while diff_norm > self.grad_tol and \
              n_iters < self.max_iters and \
              step_norm_sq >= self.diff_tol and \
              time() - t_start <= self.max_time:
            
            if n_iters == 0:
                gk = self.project(xk, -val_lambda * g, count=True) - xk
                alpha, f_new = self.armijoLS(
                    x=xk, f=f, g=g, d=gk, quad_interp=True
                )
                dd = alpha * gk
                beta = 0
            else:
                P0 = np.copy(xk)

                gk = self.project(xk, -val_lambda * g, count=True) - xk
                P1 = xk + 1/2 * gk    

                sk = s
                alpha, beta = self._pgmm_coefficients(xk, f, g, gk, sk)
                P2 = xk + alpha * gk + beta * sk

                recovery = False

                if self.problem.constraint.type not in ['L1', 'Ellipsoid']:
                    constr_P1 = self.problem.constraint.evaluate(P1)
                    idx_constr_P1_active = np.where(constr_P1 >= eta)[0]
                    
                    if len(idx_constr_P1_active) > 0:
                        constr_P2 = self.problem.constraint.evaluate(P2)

                        if np.any(constr_P2[idx_constr_P1_active] > 0):
                            recovery = True

                            alpha, f_new = self.armijoLS(
                                x=xk, f=f, g=g, d=gk, quad_interp=True
                            )
                            dd = alpha * gk

                    eta *= self.eta_dec_factor

                if not recovery:
                    dd, alpha, f_new = self.armijoCS(
                        x=xk, f=f, g=g, d=gk,
                        bezier_points=[P0, P1, P2]
                    )

            if alpha == 0:
                break

            x_new = xk + dd
            g_new = self.g(x_new)
            s = x_new - xk
            y = g_new - g
            step_norm_sq = np.dot(s, s)
            sty = np.dot(s, y)

            xnew_g, is_w = self.project(x_new, -g_new, count=True, is_warning=True)
            if is_w:
                break
            gp = xnew_g - x_new
            diff_norm = np.linalg.norm(gp, ord=np.inf)

            xk = x_new
            f = f_new
            g = g_new

            if sty <= 0:
                val_lambda = self.max_lambda
            else:
                val_lambda = min(
                    self.max_lambda,
                    max(self.min_lambda, step_norm_sq / sty),
                )

            n_iters += 1
          
        return xk, {"iters": n_iters, "f": f, "diff_norm": diff_norm, "max_c": np.max(self.problem.constraint.evaluate(xk))}

    # Implementation in Python of helper functions available at https://github.com/DiegoScuppa/PGMM
    def _pgmm_coefficients(self, x, f, g, gk, sk):

        alpha = beta = 0.5
        g_gk = np.dot(g, gk)
        g_sk = np.dot(g, sk)

        f1 = self.f(x + beta * sk)
        f2 = self.f(x + alpha * gk)
        f3 = self.f(x + alpha * gk + beta * sk)

        hessian = np.array([
            2.0 * (f2 - f - alpha * g_gk) / alpha**2,
            (f3 + f - f1 - f2) / (alpha * beta),
            2.0 * (f1 - f - beta * g_sk) / beta**2,
        ])
        return self._quadratic_simplex(
            hessian[0], hessian[1], hessian[2], g_gk, g_sk
        )

    @staticmethod
    def _quadratic_simplex(t, u, w, y, h):

        determinant = t * w - u**2
        if t > 0 and determinant > 0:
            alpha = (-w * y + u * h) / determinant
            beta = (u * y - t * h) / determinant
            if alpha >= 0 and beta >= 0 and alpha + beta <= 1:
                return alpha, beta

        f_min = 0.0
        alpha_min, beta_min = 0.0, 0.0

        candidates = [(1.0, 0.0, t / 2.0 + y), (0.0, 1.0, w / 2.0 + h)]

        if t > 0:
            alpha = -y / t
            if 0 < alpha < 1:
                candidates.append((alpha, 0.0, -y**2 / (2.0 * t)))
        if w > 0:
            beta = -h / w
            if 0 < beta < 1:
                candidates.append((0.0, beta, -h**2 / (2.0 * w)))

        edge_curvature = t - 2.0 * u + w
        if edge_curvature > 0:
            alpha = -(u - w + y - h) / edge_curvature
            if 0 < alpha < 1:
                value = (
                    0.5 * edge_curvature * alpha**2
                    + (u - w + y - h) * alpha
                    + (w / 2.0 + h)
                )
                candidates.append((alpha, 1.0 - alpha, value))

        for alpha, beta, value in candidates:
            if value < f_min:
                alpha_min, beta_min, f_min = alpha, beta, value

        return alpha_min, beta_min
    
    # LINE/CURVE SEARCHES

    def armijoLS(self, x, f, g, d, quad_interp=False, f_ref=None):

        gd = np.dot(g, d)
        if f_ref is None:
            f_ref = f

        alpha = 1
        f_trial = self.f(x + alpha * d)
        
        while (np.isnan(f_trial) or np.isinf(f_trial) or f_trial > f_ref + self.gamma * alpha * gd) and alpha > self.min_step:

            if not quad_interp:
                alpha *= self.delta
            
            else:
                alpha_temp = -0.5 * alpha**2 * gd / (f_trial - f - alpha * gd)
                if alpha_temp >= self.sigma_1 and alpha_temp <= self.sigma_2 * alpha:
                    alpha = alpha_temp
                else:
                    alpha *= self.delta

            f_trial = self.f(x + alpha * d)
        
        if alpha <= self.min_step:
            print('Warning: AR Line Search failed!')
            alpha = 0
        
        return alpha, f_trial
    

    def armijoCS(self, x, f, g, d, bezier_points, is_feasible=False, f_ref=None):

        gd = np.dot(g, d)
        if f_ref is None:
            f_ref = f
        alpha = 1
        
        alpha_reduction = False
        violated_indices = None

        while True:

            bx = getBezierCurvePoint(P0=bezier_points[0], P1=bezier_points[1], P2=bezier_points[2], t=alpha)

            if not is_feasible:
                constraint_values = self.problem.constraint.evaluate(
                    bx, indices=violated_indices
                )
                satisfied = constraint_values <= 0
                if np.all(satisfied):
                    is_feasible = True
                else:
                    if violated_indices is None:
                        violated_indices = np.flatnonzero(~satisfied)
                    else:
                        violated_indices = violated_indices[~satisfied]
                    alpha_reduction = True

            if not alpha_reduction:
                f_trial = self.f(bx)

                if not (np.isnan(f_trial) or np.isinf(f_trial)) and f_trial <= f_ref + self.gamma * alpha * gd:
                    return bx - x, alpha, f_trial
                else:
                    alpha_reduction = True

            if alpha_reduction:
                alpha *= self.delta
                alpha_reduction = False

                if alpha <= self.min_step:
                    print('Warning: Curve Search failed!')
                    
                    alpha, f_trial = self.armijoLS(
                        x=x, f=f, g=g, d=d, f_ref=f_ref
                    )
                    return alpha*d, alpha, f_trial
    
    # PROJECTIONS

    def project(self, x, s, count=False, is_warning=False):
        x_proj, is_proj = self.problem.constraint.project(x + s)

        if count and is_proj:
            self.n_proj += 1
        
        if x_proj is None:
            print('Warning: Projection failed!')
            if not is_warning:
                return x
            else:
                return x, True
        else:
            if not is_warning:
                return x_proj
            else:
                return x_proj, False
