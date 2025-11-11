#streamlit run streamlit_app3.py
import streamlit as st
import pandas as pd
from collections import defaultdict
from gurobipy import Model, GRB, quicksum
import numpy as np
from visualizer import show_gantt_chart, show_pareto_front
import matplotlib.pyplot as plt

@st.cache_data
def parse_instance(uploaded_file):
    lines = uploaded_file.getvalue().decode("utf-8").splitlines()

    i = 0
    # Skip to number of tasks
    while not lines[i].strip().isdigit():
        i += 1
    num_tasks = int(lines[i])
    i += 1
    while not lines[i].strip().isdigit():
        i += 1
    cycle_time = int(lines[i])

    task_times, values, carbon, energy, toxic = {}, {}, {}, {}, {}
    i += 1
    while lines[i] and not lines[i].startswith("<precedence"):
        try:
            parts = list(map(int, lines[i].split()))
            task = parts[0]
            task_times[task] = parts[1]
            values[task] = parts[2]
            carbon[task] = parts[3]
            energy[task] = parts[4]
            toxic[task] = parts[5]
        except ValueError:
            pass  # skip malformed lines
        i += 1

    i += 1  # skip "<precedence relations>"
    precedence_AND, precedence_OR = [], []
    while i < len(lines) and lines[i].strip() != "<end>":
        try:
            a, b, t = map(int, lines[i].split())
            if t == 1:
                precedence_AND.append((a, b))
            elif t == 2:
                precedence_OR.append((a, b))
        except ValueError:
            pass  # skip malformed lines
        i += 1

    df = pd.DataFrame({
        'Task': list(task_times.keys()),
        'Time': list(task_times.values()),
        'Value': list(values.values()),
        'Carbon': list(carbon.values()),
        'Energy': list(energy.values()),
        'Toxicity': list(toxic.values()),
    })
    df['PredecessorsAND'] = df['Task'].map(lambda t: [i for i, j in precedence_AND if j == t])
    df['PredecessorsOR'] = df['Task'].map(lambda t: [i for i, j in precedence_OR if j == t])
    return df, cycle_time, precedence_AND, precedence_OR


def compute_env_weights(df, weights):
    return (weights['Carbon'] * df['Carbon'] +
            weights['Energy'] * df['Energy'] +
            weights['Toxicity'] * df['Toxicity'])

def solve_single_objective(df, cycle_time, precedence_AND, precedence_OR,
                           alpha=1.0, beta=1.0, env_weights=None, max_stations=4, balance_penalty_weight=0.1):
    tasks = df['Task'].tolist()
    model = Model()
    model.setParam('OutputFlag', 0)

    x = {(i, s): model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{s}")
         for i in tasks for s in range(1, max_stations + 1)}

    # if task is selected it can't be assigned more then One station
    for i in tasks:
        model.addConstr(quicksum(x[i, s] for s in range(1, max_stations + 1)) <= 1)

    # Cycle time constraint
    for s in range(1, max_stations + 1):
        model.addConstr(quicksum(df.loc[df['Task'] == i, 'Time'].values[0] * x[i, s]
                                 for i in tasks) <= cycle_time)

    # AND precedence,i before j
    for i, j in precedence_AND:
        for s in range(1, max_stations + 1):
            model.addConstr(x[j, s] <= quicksum(x[i, n] for n in range(1, s + 1)))

    # OR precedence,i before j
    OR_pred_dict = defaultdict(list)
    for i, j in precedence_OR:
        OR_pred_dict[j].append(i)

    for j in OR_pred_dict:
        for s in range(1, max_stations + 1):
            model.addConstr(x[j, s] <= quicksum(x[i, n] for i in OR_pred_dict[j] for n in range(1, s + 1)))

    # Objective components
    val = quicksum(df.loc[df['Task'] == i, 'Value'].values[0] * x[i, s]
                   for i in tasks for s in range(1, max_stations + 1))
    env = quicksum(env_weights[i] * x[i, s] for i in tasks for s in range(1, max_stations + 1))

    # Balancing penalty: variance from average load
    # avg_load = quicksum(df.loc[df['Task'] == i, 'Time'].values[0]
    #                    for i in tasks) / max_stations
    penalty = quicksum(
        (quicksum(df.loc[df['Task'] == i, 'Time'].values[0] * x[i, s] for i in tasks) - cycle_time) ** 2
        for s in range(1, max_stations + 1)
    )

    model.setObjective(alpha * val - beta * env - balance_penalty_weight * penalty, GRB.MAXIMIZE)
    model.optimize()

    if model.status == GRB.OPTIMAL:
        schedule = [(i, s) for i in tasks for s in range(1, max_stations + 1) if x[i, s].X > 0.5]
        return schedule, env.getValue()
    return None, None

# ===== visualizer =====
# visualizer.py
# visualizer.py
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from collections import defaultdict


def show_gantt_chart(schedule, df, env_weighted=None, recovery_value=None, utilization=None):
    fig, ax = plt.subplots(figsize=(12, 6))
    station_tasks = defaultdict(list)
    station_loads = defaultdict(int)

    for task, station in schedule:
        time = df.loc[df['Task'] == task, 'Time'].values[0]
        station_tasks[station].append((task, time))
        station_loads[station] += time

    yticks = []
    ylabels = []
    cmap = plt.get_cmap("tab20")

    for idx, (station, tasks) in enumerate(sorted(station_tasks.items())):
        if not tasks:
            continue  # ✅ Skip empty assignments
        start = 0
        for t, dur in tasks:
            ax.broken_barh([(start, dur)], (idx - 0.4, 0.8), facecolors=cmap(t % 20))
            ax.text(start + dur / 2, idx, f"T{t}", ha='center', va='center', fontsize=10)  # ✅ Enlarged font
            start += dur
        yticks.append(idx)
        ylabels.append(f"Station {station} ({station_loads[station]} min)")

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("Time")
    ax.set_title("Gantt Chart by Station")  # ✅ Simplified title
    ax.grid(True)

    # ✅ Show metrics separately
    metrics = []
    if recovery_value is not None:
        metrics.append(f"Recovery Value: {recovery_value:.2f}")
    if env_weighted is not None:
        metrics.append(f"Weighted Env: {env_weighted:.2f}")
    if utilization is not None:
        metrics.append(f"Utilization: {utilization:.2f}")

    for i, line in enumerate(metrics):
        ax.text(0, 1.05 + i * 0.07, line, transform=ax.transAxes, fontsize=10, ha='left')

    plt.tight_layout()
    st.pyplot(fig)


def show_pareto_front(pareto):
    import plotly.express as px
    df = pd.DataFrame(pareto, columns=['Recovery Value', 'Weighted Env'])
    fig = px.scatter(df, x='Weighted Env', y='Recovery Value', hover_name=df.index.astype(str), 
                     labels={"Weighted Env": "Weighted Environmental Impact (Minimize)",
                             "Recovery Value": "Recovery Value (Maximize)"},
                     title="Pareto Front (Hover to Inspect Index)")
    st.plotly_chart(fig, use_container_width=True)


# NSGA-II solver for multi-objective optimization
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.core.repair import NoRepair

def solve_nsga2(df, cycle_time, precedence_AND, precedence_OR, env_vector, max_stations=4, balance_penalty_weight=0.5):
    num_tasks = df.shape[0]
    task_times = df['Time'].values
    task_values = df['Value'].values
    env_array = df[['Carbon', 'Energy', 'Toxicity']].values @ env_vector

    class DLBPProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=num_tasks, n_obj=2, n_constr=0, xl=0, xu=1, vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            selected = np.where(x == 1)[0]
            value = np.sum(task_values[selected])
            env = np.sum(env_array[selected])

            # Station assignment simulation
            station_loads = defaultdict(int)
            station = 1
            load = 0
            task_station = {}

            for i in selected:
                duration = task_times[i]
                if load + duration > cycle_time:
                    station += 1
                    load = 0
                load += duration
                station_loads[station] += duration
                task_station[i] = station

            station_loads = {k: v for k, v in station_loads.items() if v > 0}
            loads = list(station_loads.values())
            avg_load = np.mean(loads) if loads else 0
            variance = np.var(loads) if loads else 0
            penalty = balance_penalty_weight * variance

            # AND precedence
            for i, j in precedence_AND:
                i -= 1
                j -= 1
                if i in task_station and j in task_station:
                    if task_station[i] > task_station[j]:
                        penalty += 100

            # OR precedence
            OR_pred_dict = defaultdict(list)
            for i, j in precedence_OR:
                OR_pred_dict[j].append(i)

            for j in list(OR_pred_dict.keys()):
                j -= 1
                if j in task_station:
                    satisfied = False
                    for i in OR_pred_dict[j + 1]:
                        i -= 1
                        if i in task_station and task_station[i] <= task_station[j]:
                            satisfied = True
                            break
                    if not satisfied:
                        penalty += 100

            out["F"] = [-value + penalty, env + penalty]

    problem = DLBPProblem()
    algorithm = NSGA2(
        pop_size=50,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        repair=NoRepair()
    )
    termination = get_termination("n_gen", 50)

    res = minimize(problem, algorithm, termination, seed=42, verbose=False)
    pareto = np.array([[-f[0], f[1]] for f in res.F])
    return pareto, res.X




def extract_schedule_from_x(x, df, cycle_time):
    """Convert a binary task vector (0/1) into a station-based schedule"""
    task_times = df['Time'].values
    selected = np.where(x == 1)[0]
    station = 1
    load = 0
    station_tasks = defaultdict(list)

    for i in selected:
        duration = task_times[i]
        if load + duration > cycle_time:
            station += 1
            load = 0
        station_tasks[station].append((df.loc[i, 'Task'], duration))
        load += duration

    schedule = []
    for s, tasks in station_tasks.items():
        for task_id, _ in tasks:
            schedule.append((task_id, s))
    return schedule

# ===== Streamlit UI =====
st.title("DLBP with Environmental Considerations")

uploaded_file = st.file_uploader("Upload a problem instance", type=["txt"])
if uploaded_file:
    df, cycle_time, precedence_AND, precedence_OR = parse_instance(uploaded_file)
    st.dataframe(df.reset_index(drop=True))
    st.write("Parsed Task Data", df)
    df['PredecessorsAND'] = df['Task'].map(lambda t: [i for i, j in precedence_AND if j == t])
    df['PredecessorsOR'] = df['Task'].map(lambda t: [i for i, j in precedence_OR if j == t])

    st.write(f"Cycle Time: {cycle_time}")

    st.sidebar.title("Settings")
    mode = st.sidebar.radio("Optimization Mode", ["Single Objective", "Multi Objective"])

    carbon_wt = st.sidebar.slider("AHP: Carbon Weight", 0.0, 1.0, 0.3)
    energy_wt = st.sidebar.slider("AHP: Energy Weight", 0.0, 1.0 - carbon_wt, 0.3)
    toxic_wt = 1.0 - carbon_wt - energy_wt

    ahp_weights = {'Carbon': carbon_wt, 'Energy': energy_wt, 'Toxicity': toxic_wt}
    env_weighted = compute_env_weights(df, ahp_weights)

    if mode == "Single Objective":
        alpha = st.sidebar.slider("Alpha (value weight)", 0.0, 1.0, 0.8)
        beta = 1.0 - alpha
        if st.button("Solve Single-Objective"):
            env_dict = dict(zip(df['Task'], env_weighted))
            schedule, weighted_env = solve_single_objective(
                df, cycle_time, precedence_AND, precedence_OR,
                alpha, beta, env_dict
            )

            if schedule:
                recovery = sum(df.loc[df['Task'] == t, 'Value'].values[0] for t, _ in schedule)
                total_time_used = sum(df.loc[df['Task'] == t, 'Time'].values[0] for t, _ in schedule)
                max_station = max(s for _, s in schedule)
                utilization = total_time_used / (cycle_time * max_station)

                show_gantt_chart(schedule, df,
                                 env_weighted=weighted_env,
                                 recovery_value=recovery,
                                 utilization=utilization)
            else:
                st.error("No feasible solution found.")

    elif mode == "Multi Objective":
        if st.button("Solve Multi-Objective"):
            env_vector = np.array([ahp_weights['Carbon'], ahp_weights['Energy'], ahp_weights['Toxicity']])
            pareto, pareto_X = solve_nsga2(df, cycle_time, precedence_AND, precedence_OR, env_vector)

            if pareto.size > 0:
                st.success("Pareto Front Generated")
                st.session_state["pareto"] = pareto
                st.session_state["pareto_X"] = pareto_X

                show_pareto_front(pareto)

        if "pareto" in st.session_state:
            selected_index = st.selectbox("Select Pareto point to view schedule", range(len(st.session_state["pareto"])))
            if st.button("Show Selected Schedule"):
                selected_x = st.session_state["pareto_X"][selected_index]
                selected_schedule = extract_schedule_from_x(np.array(selected_x, dtype=int), df, cycle_time)
                selected_recovery = st.session_state["pareto"][selected_index][0]
                selected_env = st.session_state["pareto"][selected_index][1]

                # Calculate utilization
                total_time_used = sum(df.loc[df['Task'] == task, 'Time'].values[0] for task, _ in selected_schedule)
                utilization = total_time_used / (cycle_time * max(station for _, station in selected_schedule))

                st.write(f"Recovery Value: {selected_recovery:.2f}")
                st.write(f"Weighted Env: {selected_env:.2f}")
                st.write(f"Utilization: {utilization:.2f}")
                show_gantt_chart(selected_schedule, df, selected_env, selected_recovery, utilization)

                    
