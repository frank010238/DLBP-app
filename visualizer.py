# visualizer.py
import matplotlib.pyplot as plt
import numpy as np

def show_gantt_chart(schedule):
    fig, ax = plt.subplots()
    y = 1
    for task, start in schedule:
        ax.broken_barh([(start, 1)], (y, 0.9), facecolors='tab:blue')
        ax.text(start + 0.1, y + 0.4, f"Task {task}")
        y += 1
    ax.set_xlabel("Time")
    ax.set_yticks([])
    ax.set_title("Gantt Chart")
    plt.tight_layout()
    plt.show()

def show_pareto_front(pareto):
    plt.scatter(pareto[:, 0], pareto[:, 1], c='red')
    plt.xlabel("-Value (to be maximized)")
    plt.ylabel("Weighted Environmental Impact (to be minimized)")
    plt.title("Pareto Front")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
