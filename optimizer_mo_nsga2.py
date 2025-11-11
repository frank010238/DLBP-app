# optimizer_mo_nsga2.py
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination
import numpy as np

def solve_nsga2(data, env_weights):
    env_factors = data[['Carbon', 'Energy', 'Toxicity']].values @ env_weights

    class TaskSelectionProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=data.shape[0],
                             n_obj=2,
                             n_constr=0,
                             xl=0,
                             xu=1,
                             vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            value = -np.sum(x * data['Value'].values)
            env = np.sum(x * env_factors)
            out["F"] = [value, env]

    problem = TaskSelectionProblem()

    algorithm = NSGA2(pop_size=40)
    termination = get_termination("n_gen", 50)

    result = minimize(problem,
                      algorithm,
                      termination,
                      verbose=False)

    return result.F
