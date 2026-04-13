import math
from typing import Dict

import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ============================================================
# CHANGE THIS:
# import your original script as a module
# Example:
# from my_pinn_script import *
# ============================================================
from FinalProject2 import (
    STATE_NAMES,
    DEFAULT_PARAMS,
    PINN,
    PositiveParameterSet,
    make_matlab_consistent_initial_states,
    rhs,
    time_derivative,
    rk4_integrate,
)


# ============================================================
# Helper: finite-difference derivative on a uniform grid
# ============================================================
def finite_difference_derivative(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    y: (N, d)
    t: (N, 1) or (N,)
    returns: (N, d)

    Uses:
      - forward diff at first point
      - backward diff at last point
      - centered diff in the interior
    """
    if t.ndim == 2:
        t = t.squeeze(1)

    dy = torch.zeros_like(y)

    dt0 = t[1] - t[0]
    dy[0] = (y[1] - y[0]) / dt0

    dtN = t[-1] - t[-2]
    dy[-1] = (y[-1] - y[-2]) / dtN

    for i in range(1, len(t) - 1):
        dt = t[i + 1] - t[i - 1]
        dy[i] = (y[i + 1] - y[i - 1]) / dt

    return dy


# ============================================================
# Helper: per-state relative L2 error
# ============================================================
def relative_l2_per_state(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    a, b: (N, d)
    returns: (d,)
    """
    num = torch.sqrt(torch.sum((a - b) ** 2, dim=0))
    den = torch.sqrt(torch.sum(b ** 2, dim=0)) + eps
    return num / den


# ============================================================
# Main experiment
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------
    checkpoint_path = "trained_pinn_model_lbfgs_resumed.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    hidden_dim = checkpoint["hidden_dim"]
    n_hidden = checkpoint["n_hidden"]
    out_dim = checkpoint["out_dim"]
    out_multiple = checkpoint["out_multiple"]

    # --------------------------------------------------------
    # Rebuild model
    # --------------------------------------------------------
    model = PINN(
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        out_dim=out_dim,
        out_multiple=out_multiple,
    ).to(device)

    param_module = PositiveParameterSet(
        param_dict=DEFAULT_PARAMS,
        learnable_params=checkpoint["learnable_params"],
        seed=None,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    param_module.load_state_dict(checkpoint["param_module_state_dict"])
    model.eval()

    # --------------------------------------------------------
    # Build dense time grid
    # --------------------------------------------------------
    t_start = 0.01
    t_end = 10.0
    n_dense = 5000

    t_dense = torch.linspace(t_start, t_end, n_dense, device=device, dtype=torch.float32).reshape(-1, 1)
    t_dense_req = t_dense.clone().detach().requires_grad_(True)

    # --------------------------------------------------------
    # True parameters
    # --------------------------------------------------------
    true_params: Dict[str, torch.Tensor] = {
        k: torch.tensor(float(v), device=device, dtype=torch.float32)
        for k, v in DEFAULT_PARAMS.items()
    }

    # --------------------------------------------------------
    # Initial condition consistent with your simulator
    # --------------------------------------------------------
    _, y0_post_event, _ = make_matlab_consistent_initial_states(device=device, dtype=torch.float32)

    # --------------------------------------------------------
    # 1) Network states and autograd derivative
    # --------------------------------------------------------
    y_net = model(t_dense_req)                  # (N, d)
    dy_net = time_derivative(y_net, t_dense_req)  # (N, d)

    # --------------------------------------------------------
    # 2) ODE RHS evaluated on network states using TRUE params
    # --------------------------------------------------------
    f_on_net_true = rhs(t_dense_req, y_net, true_params)   # (N, d)

    # --------------------------------------------------------
    # 3) True trajectory from simulator + finite-difference derivative
    # --------------------------------------------------------
    with torch.no_grad():
        y_true = rk4_integrate(y0_post_event, t_dense.squeeze(1), true_params)  # (N, d)

    dy_true_fd = finite_difference_derivative(y_true, t_dense)

    # --------------------------------------------------------
    # 4) ODE RHS evaluated on true trajectory using TRUE params
    # --------------------------------------------------------
    with torch.no_grad():
        f_on_true = rhs(t_dense, y_true, true_params)

    # --------------------------------------------------------
    # Error summaries
    # --------------------------------------------------------
    rel_net_vs_rhs = relative_l2_per_state(dy_net.detach(), f_on_net_true.detach())
    rel_truefd_vs_rhs = relative_l2_per_state(dy_true_fd.detach(), f_on_true.detach())
    rel_state_fit = relative_l2_per_state(y_net.detach(), y_true.detach())

    print("\nPer-state relative L2 errors")
    print(f"{'State':<28} {'net_deriv vs rhs(net,true)':>24} {'FD(true) vs rhs(true,true)':>24} {'net_state vs true_state':>24}")
    for i, name in enumerate(STATE_NAMES):
        print(
            f"{name:<28} "
            f"{float(rel_net_vs_rhs[i]):>24.6e} "
            f"{float(rel_truefd_vs_rhs[i]):>24.6e} "
            f"{float(rel_state_fit[i]):>24.6e}"
        )

    print("\nMean relative errors")
    print("mean net_deriv vs rhs(net,true):     ", float(rel_net_vs_rhs.mean()))
    print("mean FD(true) vs rhs(true,true):     ", float(rel_truefd_vs_rhs.mean()))
    print("mean net_state vs true_state:        ", float(rel_state_fit.mean()))

    # --------------------------------------------------------
    # Plot 1: state comparison
    # --------------------------------------------------------
    t_np = t_dense.detach().cpu().numpy().squeeze()
    y_net_np = y_net.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()

    n_states = len(STATE_NAMES)
    ncols = 3
    nrows = math.ceil(n_states / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = axes.flatten()

    for i, state_name in enumerate(STATE_NAMES):
        axes[i].plot(t_np, y_true_np[:, i], label="True trajectory")
        axes[i].plot(t_np, y_net_np[:, i], "--", label="Network")
        axes[i].set_title(state_name)
        axes[i].set_xlabel("Time")
        axes[i].set_ylabel("State value")
        axes[i].legend()

    for j in range(n_states, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 2: derivative comparison on network states
    # --------------------------------------------------------
    dy_net_np = dy_net.detach().cpu().numpy()
    f_on_net_true_np = f_on_net_true.detach().cpu().numpy()

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = axes.flatten()

    for i, state_name in enumerate(STATE_NAMES):
        axes[i].plot(t_np, dy_net_np[:, i], label="d/dt network(t)")
        axes[i].plot(t_np, f_on_net_true_np[:, i], "--", label="rhs(network(t), true params)")
        axes[i].set_title(state_name)
        axes[i].set_xlabel("Time")
        axes[i].set_ylabel("Derivative")
        axes[i].legend()

    for j in range(n_states, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 3: finite-difference true derivative vs rhs(true)
    # --------------------------------------------------------
    dy_true_fd_np = dy_true_fd.detach().cpu().numpy()
    f_on_true_np = f_on_true.detach().cpu().numpy()

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = axes.flatten()

    for i, state_name in enumerate(STATE_NAMES):
        axes[i].plot(t_np, dy_true_fd_np[:, i], label="FD derivative of true trajectory")
        axes[i].plot(t_np, f_on_true_np[:, i], "--", label="rhs(true trajectory, true params)")
        axes[i].set_title(state_name)
        axes[i].set_xlabel("Time")
        axes[i].set_ylabel("Derivative")
        axes[i].legend()

    for j in range(n_states, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 4: absolute derivative residuals
    # --------------------------------------------------------
    resid_net = (dy_net.detach() - f_on_net_true.detach()).abs().cpu().numpy()
    resid_true = (dy_true_fd.detach() - f_on_true.detach()).abs().cpu().numpy()

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = axes.flatten()

    for i, state_name in enumerate(STATE_NAMES):
        axes[i].plot(t_np, resid_net[:, i], label="|d/dt net - rhs(net,true)|")
        axes[i].plot(t_np, resid_true[:, i], "--", label="|FD(true) - rhs(true,true)|")
        axes[i].set_title(state_name)
        axes[i].set_xlabel("Time")
        axes[i].set_ylabel("Absolute residual")
        axes[i].set_yscale("log")
        axes[i].legend()

    for j in range(n_states, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()