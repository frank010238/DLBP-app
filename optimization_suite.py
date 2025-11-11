# optimization_suite.py

import pandas as pd
import numpy as np
from ahp import compute_ahp_weights
from optimizer_single import solve_single_objective
from optimizer_mo_nsga2 import solve_nsga2
from optimizer_mo_rl import solve_rl
from visualizer import show_gantt_chart, show_pareto_front


def load_problem_data():
    data = pd.DataFrame({
        'Task': [1, 2, 3, 4, 5],
        'Time': [5, 3, 4, 2, 6],
        'Value': [10, 7, 8, 6, 12],
        'Carbon': [2.0, 1.5, 1.8, 1.2, 2.5],
        'Energy': [3.0, 2.5, 2.8, 2.2, 3.5],
        'Toxicity': [1.0, 1.5, 1.2, 1.1, 1.9],
        'PredecessorsAND': [[], [1], [1], [2, 3], [4]],
        'PredecessorsOR': [[], [], [], [], []],
    })
    return data


def main():
    # 1. Load data
    data = load_problem_data()

    # 2. User input for AHP
    print("Enter AHP pairwise comparisons (Carbon, Energy, Toxicity):")
    matrix = np.array([
        list(map(float, input("Row 1 (Carbon vs [C,E,T]): ").split())),
        list(map(float, input("Row 2 (Energy vs [C,E,T]): ").split())),
        list(map(float, input("Row 3 (Toxicity vs [C,E,T]): ").split())),
    ])
    env_weights = compute_ahp_weights(matrix)

    print("\nEnter alpha (value weight) and beta (environmental impact weight):")
    alpha = float(input("alpha (e.g., 1.0): "))
    beta = float(input("beta (e.g., 1.0): "))

    print("\nChoose optimization type:")
    print("1: Single Objective (Gurobi)")
    print("2: Multi-Objective NSGA-II")
    print("3: Multi-Objective RL")
    opt_type = input("Your choice [1/2/3]: ")

    if opt_type == "1":
        result = solve_single_objective(data, env_weights, alpha, beta)
        show_gantt_chart(result['schedule'])
        print("Total Recovery Value:", result['total_value'])
        print("Weighted Environmental Impact:", result['weighted_env'])
        print("Resource Utilization:", result['utilization'])

    elif opt_type == "2":
        pareto = solve_nsga2(data, env_weights)
        show_pareto_front(pareto)

    elif opt_type == "3":
        pareto = solve_rl(data, env_weights)
        show_pareto_front(pareto)

    else:
        print("Invalid option. Exit.")


if __name__ == '__main__':
    main()
