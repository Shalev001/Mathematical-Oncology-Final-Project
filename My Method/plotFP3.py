import torch
import numpy as np
import matplotlib.pyplot as plt

from FinalProject2 import (
    STATE_NAMES,
    IDX,
    DEFAULT_PARAMS,
    PositiveParameterSet,
    rk4_integrate,
    make_matlab_consistent_initial_states,
    LEARNABLE_PARAMS,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32


def simulate_true_solution(t_eval, y0):
    true_params = {
        k: torch.tensor(float(v), device=device, dtype=dtype)
        for k, v in DEFAULT_PARAMS.items()
    }
    return rk4_integrate(y0, t_eval, true_params)


def simulate_with_param_module(param_module, t_eval, y0):
    params = param_module.as_dict()
    return rk4_integrate(y0, t_eval, params)


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    # ------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------
    t_start = 0.01
    t_end = 10.0
    num_time_points = 1000
    # param_checkpoint_path = "param_module_lbfgs.pt"   # change if needed
    # param_checkpoint_path = "param_module.pt"
    param_checkpoint_path = "param_module_constrained.pt"

    # ------------------------------------------------------------
    # Initial condition and time grid
    # ------------------------------------------------------------
    y0_raw, y0_post_event, _ = make_matlab_consistent_initial_states(
        device=device,
        dtype=dtype,
    )

    t_eval = torch.linspace(
        t_start,
        t_end,
        num_time_points,
        device=device,
        dtype=dtype,
    )

    # ------------------------------------------------------------
    # Build and load saved parameter module
    # ------------------------------------------------------------
    param_module = PositiveParameterSet(
        DEFAULT_PARAMS,
        LEARNABLE_PARAMS,
        seed=0,
    ).to(device)

    state_dict = torch.load(param_checkpoint_path, map_location=device)
    param_module.load_state_dict(state_dict)
    param_module.eval()

    # ------------------------------------------------------------
    # Simulate true and fitted trajectories
    # ------------------------------------------------------------
    with torch.no_grad():
        y_true = simulate_true_solution(t_eval, y0_post_event)
        y_fit = simulate_with_param_module(param_module, t_eval, y0_post_event)

    t_np = t_eval.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    y_fit_np = y_fit.detach().cpu().numpy()

    # ------------------------------------------------------------
    # Print recovered vs true parameters
    # ------------------------------------------------------------
    recovered_params = {
        name: float(param_module.as_dict()[name].detach().cpu())
        for name in LEARNABLE_PARAMS
    }
    true_params = {
        name: float(DEFAULT_PARAMS[name])
        for name in LEARNABLE_PARAMS
    }

    print("\nRecovered vs true parameters:")
    for name in LEARNABLE_PARAMS:
        print(
            f"{name:20s} "
            f"recovered = {recovered_params[name]:12.6g} | "
            f"true = {true_params[name]:12.6g}"
        )

    # ------------------------------------------------------------
    # Plot 1: all states on one big graph
    # ------------------------------------------------------------
    plt.figure(figsize=(14, 9))

    for j in range(len(STATE_NAMES)):
        plt.plot(
            t_np,
            y_true_np[:, j],
            linewidth=1.2,
            label=f"{STATE_NAMES[j]} (true)" if j < 4 else None
        )
        plt.plot(
            t_np,
            y_fit_np[:, j],
            "--",
            linewidth=1.2,
            label=f"{STATE_NAMES[j]} (fit)" if j < 4 else None
        )

    plt.xlabel("Time")
    plt.ylabel("State value")
    plt.title("All states: true vs fitted trajectories")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8)
    plt.tight_layout()
    #plt.savefig("All states: true vs fitted trajectories.png")
    plt.show()

    # Optional log-scale version
    plt.figure(figsize=(14, 9))

    eps = 1e-8
    for j in range(len(STATE_NAMES)):
        plt.plot(
            t_np,
            np.maximum(y_true_np[:, j], eps),
            linewidth=1.2,
            label=f"{STATE_NAMES[j]} (true)" if j < 4 else None
        )
        plt.plot(
            t_np,
            np.maximum(y_fit_np[:, j], eps),
            "--",
            linewidth=1.2,
            label=f"{STATE_NAMES[j]} (fit)" if j < 4 else None
        )

    plt.yscale("log")
    plt.xlabel("Time")
    plt.ylabel("State value (log scale)")
    plt.title("All states: true vs fitted trajectories (log scale)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8)
    plt.tight_layout()
    #plt.savefig("All states: true vs fitted trajectories (log scale).png")
    plt.show()

    # ------------------------------------------------------------
    # Plot 2: each state separately
    # ------------------------------------------------------------
    n_states = len(STATE_NAMES)
    ncols = 3
    nrows = int(np.ceil(n_states / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for j, state_name in enumerate(STATE_NAMES):
        ax = axes[j]
        ax.plot(t_np, y_true_np[:, j], label="True")
        ax.plot(t_np, y_fit_np[:, j], "--", label="Fit")
        ax.set_title(state_name, fontsize=10)
        ax.set_xlabel("Time")
        ax.grid(True, linestyle="--", alpha=0.5)

    for j in range(n_states, len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("State-by-state trajectory comparison", fontsize=14)
    plt.tight_layout()
    #plt.savefig("State-by-state trajectory comparison.png")
    plt.show()

    n_states = len(STATE_NAMES)
    ncols = 3
    nrows = int(np.ceil(n_states / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for j, state_name in enumerate(STATE_NAMES):
        ax = axes[j]
        ax.plot(t_np, y_true_np[:, j], label="True")
        ax.plot(t_np, y_fit_np[:, j], "--", label="Fit")
        ax.set_title(state_name, fontsize=10)
        ax.set_xlabel("Time")
        ax.set_yscale('log')
        ax.grid(True, linestyle="--", alpha=0.5)

    for j in range(n_states, len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("State-by-state trajectory comparison", fontsize=14)
    plt.tight_layout()
    #plt.savefig("Log State-by-state trajectory comparison.png")
    plt.show()

    # ------------------------------------------------------------
    # Plot 3: recovered vs true parameters
    # ------------------------------------------------------------
    param_names = LEARNABLE_PARAMS
    true_vals = np.array([true_params[name] for name in param_names], dtype=float)
    rec_vals = np.array([recovered_params[name] for name in param_names], dtype=float)

    x = np.arange(len(param_names))
    width = 0.38
    eps = 1e-16

    plt.figure(figsize=(16, 6))
    plt.bar(x - width / 2, np.maximum(true_vals, eps), width, label="True")
    plt.bar(x + width / 2, np.maximum(rec_vals, eps), width, label="Recovered")
    plt.yscale("log")
    plt.xticks(x, param_names, rotation=90)
    plt.ylabel("Parameter value")
    plt.title("Recovered vs true parameters")
    plt.legend()
    plt.tight_layout()
    #plt.savefig("Recovered vs true parameters.png")
    plt.show()