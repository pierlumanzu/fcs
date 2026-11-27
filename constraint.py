from abc import abstractmethod, ABC
import numpy as np
from gurobipy import Model, GRB, GurobiError


class ConstraintFactory:
    @staticmethod
    def create_constraint(type, **kwargs):
        if type == "L1":
            return L1BallConstraint(kwargs['c'], kwargs['R'])
        elif type == "Ell":
            return EllipsoidConstraint(kwargs['c'], kwargs['P'], kwargs['R'])
        elif type == "Com":
            return ComplexConstraint(kwargs['cc'], kwargs['R'], kwargs['w'], kwargs['hc'], kwargs['lb'], kwargs['ub'])
        elif type == "Box":
            return BoxConstraint(kwargs['lb'], kwargs['ub'])
        else:
            raise ValueError(f"Unknown constraint type: {type}")


class Constraint(ABC):

    def __init__(self, type, lb=-np.inf, ub=np.inf):
        self._type = type

        self.lb = lb
        self.ub = ub

    @abstractmethod
    def evaluate(self, x, indices=None):
        pass

    def _is_satisfied(self, x):
        return np.all(self.evaluate(x) <= 0)
        
    @abstractmethod
    def get_feasible_point(self):
        pass
    
    @abstractmethod
    def evaluate_for_gurobi(self, y):
        pass

    def project(self, x):
        if self._is_satisfied(x):
            return x, False
        else:
            try:
                model = Model("{} - Projection".format(self.type))
                model.setParam("OutputFlag", False)

                y = model.addMVar(shape=len(x), lb=self.lb, ub=self.ub, name="y")

                model.setObjective(0.5 * ((y - x) @ (y - x)), GRB.MINIMIZE)

                for efg in self.evaluate_for_gurobi(y):
                    model.addConstr(efg <= 0)

                model.update()
                model.optimize()

                if model.Status == GRB.OPTIMAL:
                    return y.X, True
                else:
                    return None, True

            except (AttributeError, GurobiError):
                return None, True
        
    @property
    def type(self):
        return self._type
    

class L1BallConstraint(Constraint):
    """L1-norm ball of radius R centered at c."""

    def __init__(self, c, R):
        super().__init__("L1Ball")

        self.c = c
        self.R = R

    def evaluate(self, x, indices=None):
        if indices is None:
            return np.array([np.linalg.norm(x - self.c, 1) - self.R])

        indices = np.asarray(indices, dtype=int).reshape(-1)
        if np.any(indices != 0):
            raise IndexError("Constraint index out of range")
        if indices.size == 0:
            return np.empty(0)
        value = np.linalg.norm(x - self.c, 1) - self.R
        return np.full(indices.shape, value)

    def get_feasible_point(self):
        return np.copy(self.c)

    def evaluate_for_gurobi(self, y):
        raise NotImplementedError('L1 ball is not expressible as a single Gurobi expression')

    def project(self, x):

        if self._is_satisfied(x):
            return x, False

        v = x - self.c
        u = np.sort(np.abs(v))[::-1]
        sv = np.cumsum(u)
        k = np.arange(1, len(u) + 1)
        idx = np.nonzero(u * k > sv - self.R)[0]
        rho = idx[-1] + 1 if len(idx) > 0 else len(u)
        theta = (sv[rho - 1] - self.R) / rho

        return self.c + np.sign(v) * np.maximum(np.abs(v) - theta, 0), True


class EllipsoidConstraint(Constraint):

    def __init__(self, c, P, R):
        super().__init__("Ellipsoid")

        self.c = c
        self.P = P
        self.R = R

    def evaluate(self, x, indices=None):
        if indices is None:
            diff = x - self.c
            return np.array([np.dot(diff, np.dot(self.P, diff)) - self.R**2])

        indices = np.asarray(indices, dtype=int).reshape(-1)
        if np.any(indices != 0):
            raise IndexError("Constraint index out of range")
        if indices.size == 0:
            return np.empty(0)
        diff = x - self.c
        value = np.dot(diff, np.dot(self.P, diff)) - self.R**2
        return np.full(indices.shape, value)
    
    def get_feasible_point(self):
        return np.copy(self.c)
    
    def evaluate_for_gurobi(self, y):
        return [(y - self.c) @ self.P @ (y - self.c) - self.R**2]
    

class ComplexConstraint(Constraint):
    """Intersection of a ball, linear halfspaces and variable bounds."""

    def __init__(self, cc, R, w, hc, lb, ub):
        super().__init__("Complex", lb=lb, ub=ub)

        self.cc = cc
        self.R = R
        self.w = np.atleast_2d(np.asarray(w, dtype=float))
        if self.w.ndim != 2 or self.w.shape[1] != np.size(cc):
            raise ValueError("Halfspace normals must have one column per variable")
        self.hc = np.broadcast_to(np.asarray(hc, dtype=float), (self.w.shape[0],))

    def evaluate(self, x, indices=None):
        if indices is None:
            return np.concatenate((
                np.array([np.linalg.norm(x - self.cc)**2 - self.R**2]),
                self.w @ x - self.hc,
                self.lb - x,
                x - self.ub,
            ), axis=0)

        indices = np.asarray(indices, dtype=int).reshape(-1)
        n = x.size
        linear_end = 1 + self.w.shape[0]
        if np.any((indices < 0) | (indices >= linear_end + 2 * n)):
            raise IndexError("Constraint index out of range")

        values = np.empty(indices.size, dtype=float)
        sphere_mask = indices == 0
        linear_mask = (indices >= 1) & (indices < linear_end)
        lower_mask = (indices >= linear_end) & (indices < linear_end + n)
        upper_mask = indices >= linear_end + n

        if np.any(sphere_mask):
            values[sphere_mask] = np.linalg.norm(x - self.cc)**2 - self.R**2
        if np.any(linear_mask):
            linear_indices = indices[linear_mask] - 1
            values[linear_mask] = self.w[linear_indices] @ x - self.hc[linear_indices]
        lower_indices = indices[lower_mask] - linear_end
        if lower_indices.size:
            lower_bounds = np.broadcast_to(self.lb, x.shape)
            values[lower_mask] = lower_bounds[lower_indices] - x[lower_indices]
        upper_indices = indices[upper_mask] - linear_end - n
        if upper_indices.size:
            upper_bounds = np.broadcast_to(self.ub, x.shape)
            values[upper_mask] = x[upper_indices] - upper_bounds[upper_indices]
        return values
    
    def get_feasible_point(self):
        return np.copy(self.cc)
    
    def evaluate_for_gurobi(self, y):
        return [(y - self.cc) @ (y - self.cc) - self.R**2, self.w @ y - self.hc]
    

class BoxConstraint(Constraint):

    def __init__(self, lb, ub):
        super().__init__("Box", lb=lb, ub=ub)

    def evaluate(self, x, indices=None):
        if indices is None:
            return np.concatenate((self.lb - x, x - self.ub), axis=0)

        indices = np.asarray(indices, dtype=int).reshape(-1)
        n = x.size
        if np.any((indices < 0) | (indices >= 2 * n)):
            raise IndexError("Constraint index out of range")

        values = np.empty(indices.size, dtype=float)
        lower_mask = indices < n
        upper_mask = ~lower_mask
        lower_indices = indices[lower_mask]
        if lower_indices.size:
            lower_bounds = np.broadcast_to(self.lb, x.shape)
            values[lower_mask] = lower_bounds[lower_indices] - x[lower_indices]
        upper_indices = indices[upper_mask] - n
        if upper_indices.size:
            upper_bounds = np.broadcast_to(self.ub, x.shape)
            values[upper_mask] = x[upper_indices] - upper_bounds[upper_indices]
        return values
    
    def get_feasible_point(self):
        return (self.lb + self.ub) / 2 
    
    def evaluate_for_gurobi(self, y):
        return []
    
    def project(self, x):
        if self._is_satisfied(x):
            return x, False
        else:
            return np.minimum(np.maximum(x, self.lb), self.ub), True
