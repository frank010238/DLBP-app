# optimizer_single.py
import gurobipy as gp
from gurobipy import GRB
import numpy as np

def solve_single_objective(data, env_weights, alpha, beta):
    env_factors = data[['Carbon', 'Energy', 'Toxicity']].values @ env_weights
    model = gp.Model("SingleObjective")

    x = model.addVars(data.shape[0], vtype=GRB.BINARY, name="x")

    # Calculate objective
    val = sum(data.loc[i, 'Value'] * x[i] for i in range(data.shape[0]))
    env = sum(env_factors[i] * x[i] for i in range(data.shape[0]))
    model.setObjective(alpha * val - beta * env, GRB.MAXIMIZE)

    # Precedence constraints (AND only for now)
    for i in range(data.shape[0]):
        for pred in data.loc[i, 'PredecessorsAND']:
            model.addConstr(x[pred-1] <= x[i])

    model.optimize()

    schedule = [(i+1, x[i].x) for i in range(data.shape[0]) if x[i].x > 0.5]
    total_value = sum(data.loc[i, 'Value'] for i in range(data.shape[0]) if x[i].x > 0.5)
    weighted_env = sum(env_factors[i] for i in range(data.shape[0]) if x[i].x > 0.5)
    utilization = sum(data.loc[i, 'Time'] for i in range(data.shape[0]) if x[i].x > 0.5) / sum(data['Time'])

    return {
        'schedule': schedule,
        'total_value': total_value,
        'weighted_env': weighted_env,
        'utilization': utilization,
    }
