import os
from abc import ABC, abstractmethod
import pycutest
import numpy as np
from scipy.io import loadmat

from constraint import ConstraintFactory

class Problem(ABC):
    
    def __init__(self):
        self._x0 = None
        self._constraint = None
        self._x_star = None

    @abstractmethod
    def f(self, x):
        raise NotImplementedError

    @abstractmethod
    def f_g(self, x):
        raise NotImplementedError

    @abstractmethod
    def g(self, x):
        raise NotImplementedError
    
    @property
    def constraint(self):
        return self._constraint
    
    @constraint.setter
    def constraint(self, constraint):
        self._constraint = ConstraintFactory.create_constraint(type=constraint['name'].split('_')[0], **constraint['params']) if constraint else None
    
    @property
    def x0(self):
        return self._x0

    @x0.setter
    def x0(self, x0):
        self._x0 = x0

    @property
    def x_star(self):
        return self._x_star

    @x_star.setter
    def x_star(self, x_star):
        self._x_star = x_star

    @property
    @abstractmethod
    def lb(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def ub(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def n(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self):
        raise NotImplementedError


class CutestProblem(Problem):

    def __init__(self, name):
        super().__init__()
        self.p = pycutest.import_problem(name)
        self._x0 = np.copy(self.p.x0)

    def f(self, x):
        return self.p.obj(x)

    def f_g(self, x):
        return self.p.obj(x, gradient=True)

    def g(self, x):
        _, gr = self.p.obj(x, gradient=True)
        return gr

    @property
    def lb(self):
        return self.p.bl

    @property
    def ub(self):
        return self.p.bu

    @property
    def n(self):
        return self.p.n

    @property
    def name(self):
        return self.p.name


class LogisticRegression(Problem):

    def __init__(self, name):
        super().__init__()
        data = loadmat(os.path.join("lr_problems", name, f"{name}.mat"))
        
        self.__X = np.asarray(data["X"], dtype=float)
        self.__y = np.asarray(data["y"], dtype=float).ravel()

        self._x0 = np.zeros(self.__X.shape[1])
        self.__name = name

    def f(self, x):
        return np.mean(np.logaddexp(0.0, -self.__y * (self.__X @ x)))

    def f_g(self, x):
        return self.f(x), self.g(x)

    def g(self, x):
        expon = np.exp(-self.__y * (self.__X @ x))
        frac = (-self.__y * expon) / (1.0 + expon)
        return (self.__X.T @ frac) / self.__y.size

    @property
    def lb(self):
        return -np.inf * np.ones(self.__X.shape[1])

    @property
    def ub(self):
        return np.inf * np.ones(self.__X.shape[1])

    @property
    def n(self):
        return self.__X.shape[1]

    @property
    def name(self):
        return self.__name
