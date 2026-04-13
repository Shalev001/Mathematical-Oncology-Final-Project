import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from FinalProject2 import (
    STATE_NAMES,
    IDX,
    DEFAULT_PARAMS,
    rhs,
    rk4_integrate,
    make_matlab_consistent_initial_states,
    LEARNABLE_PARAMS,
)

def _safe_name(name: str) -> str:
    return (
        name.replace(":", "__COLON__")
            .replace("-", "__DASH__")
            .replace(" ", "__SPACE__")
            .replace("/", "__SLASH__")
            .replace(".", "__DOT__")
    )

class PositiveParameterSet(nn.Module):
    def __init__(
        self,
        param_dict: Dict[str, float],
        learnable_params: List[str],
        seed: Optional[int] = 0,
    ):
        super().__init__()
        self.learnable_names = set(learnable_params)
        self.name_to_buffer = {}

        torch.manual_seed(seed)

        for name, value in param_dict.items():
            v = float(value)

            if name in self.learnable_names:
                init_val = torch.rand(1).item()
                raw = torch.log(torch.expm1(torch.tensor(init_val, dtype=torch.float32)))
                self.register_parameter(f"{_safe_name(name)}__raw", nn.Parameter(raw))
            else:
                buf_name = f"{_safe_name(name)}__buf"
                self.register_buffer(buf_name, torch.tensor(v, dtype=torch.float32))
                self.name_to_buffer[name] = buf_name

    def get(self, name: str) -> torch.Tensor:
        if name in self.learnable_names:
            return F.softplus(getattr(self, f"{_safe_name(name)}__raw"))
        return getattr(self, self.name_to_buffer[name])

    def as_dict(self) -> Dict[str, torch.Tensor]:
        out = {}
        for name in self.name_to_buffer:
            out[name] = getattr(self, self.name_to_buffer[name])
        for name in self.learnable_names:
            out[name] = self.get(name)
        return out

def simulate_with_param_module(
    param_module: nn.Module,
    t_eval: torch.Tensor,
    y0: torch.Tensor,
) -> torch.Tensor:
    """
    Simulate the ODE using the current learnable parameters.
    Returns shape: (N, n_states)
    """
    params = param_module.as_dict()
    y_pred = rk4_integrate(y0, t_eval, params)
    return y_pred


def simulate_true_solution(
    t_eval: torch.Tensor,
    y0: torch.Tensor,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """
    Simulate the ODE using the default 'true' parameters.
    Returns shape: (N, n_states)
    """
    true_params = {
        k: torch.tensor(float(v), device=device, dtype=dtype)
        for k, v in DEFAULT_PARAMS.items()
    }
    y_true = rk4_integrate(y0, t_eval, true_params)
    return y_true


def parameter_trajectory_loss(
    param_module: nn.Module,
    t_eval: torch.Tensor,
    y0: torch.Tensor,
    y_true: torch.Tensor,
    state_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    """
    Compute trajectory MSE between the current parameterized simulation
    and the true simulation.

    Returns
    -------
    loss : scalar tensor
    info : dict with floats
    y_pred : predicted trajectory
    """
    y_pred = simulate_with_param_module(param_module, t_eval, y0)

    if state_weights is None:
        loss = torch.mean((y_pred - y_true) ** 2)
    else:
        # state_weights shape should be (n_states,)
        w = state_weights.reshape(1, -1)
        loss = torch.mean(((y_pred - y_true) / (w + 1e-12)) ** 2)

    info = {
        "mse": float(loss.detach().cpu()),
    }
    return loss, info, y_pred


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    torch.manual_seed(42)
    np.random.seed(42)

    # ============================================================
    # Time setup
    # ============================================================
    t_start = 0.01
    t_end = 10.0
    num_time_points = 200

    # Use the same post-event initial condition logic as your file
    y0_raw, y0_post_event, _ = make_matlab_consistent_initial_states(
        device=device,
        dtype=dtype,
    )

    # Evaluation grid
    t_eval = torch.linspace(
        t_start,
        t_end,
        num_time_points,
        device=device,
        dtype=dtype,
    )

    # ============================================================
    # Generate true trajectory from DEFAULT_PARAMS
    # ============================================================
    with torch.no_grad():
        y_true = simulate_true_solution(
            t_eval=t_eval,
            y0=y0_post_event,
            device=device,
            dtype=dtype,
        )

    # Optional normalization by per-state scale
    # This usually helps because your states have very different magnitudes.
    state_scales = torch.max(torch.abs(y_true), dim=0).values
    state_scales = torch.clamp(state_scales, min=1.0)

    print(state_scales)

    # ============================================================
    # Learnable parameter container
    # ============================================================
    param_module = PositiveParameterSet(
        DEFAULT_PARAMS,
        LEARNABLE_PARAMS,
        seed=0,
    ).to(device)

    print("\nInitial learnable parameter values:")
    with torch.no_grad():
        current_params = param_module.as_dict()
        for name in LEARNABLE_PARAMS:
            print(f"{name}: {float(current_params[name].detach().cpu()):.6g}")

    # ============================================================
    # Optimizer
    # ============================================================
    optimizer = torch.optim.Adam(param_module.parameters(), lr=4e-2)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9995)

    epochs = 500
    train_history = []
    param_history = []

    # ============================================================
    # Optimization loop
    # ============================================================
    for epoch in range(epochs):
        optimizer.zero_grad()

        loss, info, y_pred = parameter_trajectory_loss(
            param_module=param_module,
            t_eval=t_eval,
            y0=y0_post_event,
            y_true=y_true,
            state_weights=state_scales,
        )

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Save scalar parameter values, not tensors with graph history
        with torch.no_grad():
            current_vals = []
            current_dict = param_module.as_dict()
            for name in LEARNABLE_PARAMS:
                current_vals.append(float(current_dict[name].detach().cpu()))
            param_history.append(current_vals)

        train_history.append(info)

        if epoch % 1 == 0:
            lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:5d} | mse = {info['mse']:.6e} | lr = {lr:.6e}")

    # ============================================================
    # Final recovered parameters
    # ============================================================
    with torch.no_grad():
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

    # ============================================================
    # Final predicted trajectory
    # ============================================================
    with torch.no_grad():
        y_fit = simulate_with_param_module(param_module, t_eval, y0_post_event)

    # ============================================================
    # Save parameters
    # ============================================================
    torch.save(param_module.state_dict(), "param_module.pt")
    
    # ============================================================
    # Save histories
    # ============================================================
    param_history = np.array(param_history, dtype=float)
    np.savetxt("ParamHistory.csv", param_history, delimiter=",", fmt="%.8e")

    loss_history = np.array([entry["mse"] for entry in train_history], dtype=float)
    np.savetxt("LossHistory.csv", loss_history, delimiter=",", fmt="%.8e")

    # ============================================================
    # Plot loss history
    # ============================================================
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Trajectory MSE")
    plt.title("Parameter fitting loss history")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("Parameter fitting loss history.png")
    plt.show()

    # ============================================================
    # Plot a few representative states: true vs fit
    # ============================================================
    states_to_plot = [
        "Hematopoietic Stem Cell",
        "MPP",
        "GMP",
        "Gran-lin",
        "Prolif:Neutrophil-lin",
    ]

    t_cpu = t_eval.detach().cpu().numpy()
    y_true_cpu = y_true.detach().cpu().numpy()
    y_fit_cpu = y_fit.detach().cpu().numpy()

    for state_name in states_to_plot:
        j = IDX[state_name]
        plt.figure(figsize=(8, 4))
        plt.plot(t_cpu, y_true_cpu[:, j], label=f"True: {state_name}")
        plt.plot(t_cpu, y_fit_cpu[:, j], "--", label=f"Fit: {state_name}")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.title(state_name)
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"State{j}.png")
        plt.show()

    # ============================================================
    # Bar plot: recovered vs true parameters
    # ============================================================
    param_names = LEARNABLE_PARAMS
    true_vals = np.array([true_params[name] for name in param_names], dtype=float)
    rec_vals = np.array([recovered_params[name] for name in param_names], dtype=float)

    eps = 1e-16
    true_vals_safe = np.maximum(true_vals, eps)
    rec_vals_safe = np.maximum(rec_vals, eps)

    x = np.arange(len(param_names))
    width = 0.38

    plt.figure(figsize=(14, 5))
    plt.bar(x - width / 2, true_vals_safe, width, label="True")
    plt.bar(x + width / 2, rec_vals_safe, width, label="Recovered")
    plt.yscale("log")
    plt.xticks(x, param_names, rotation=90)
    plt.ylabel("Parameter value")
    plt.title("Recovered vs true parameters")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Recovered vs true parameters.png")
    plt.show()

    plt.figure(figsize=(12, 8))

    t_np = t_eval.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    y_fit_np = y_fit.detach().cpu().numpy()

    n_states = y_true_np.shape[1]

    for j in range(n_states):
        state_name = STATE_NAMES[j]

        # True = solid line
        plt.plot(
            t_np,
            y_true_np[:, j],
            linewidth=1.5,
            label=f"{state_name} (true)" if j < 5 else None  # avoid huge legend
        )

        # Fit = dashed line
        plt.plot(
            t_np,
            y_fit_np[:, j],
            linestyle="--",
            linewidth=1.5,
            label=f"{state_name} (fit)" if j < 5 else None
        )

    plt.xlabel("Time")
    plt.ylabel("State value")
    plt.title("All states: true vs fitted trajectories")

    # Optional: limit legend size (full legend would be massive)
    plt.legend(loc="upper right", fontsize=8)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("All states: true vs fitted trajectories.png")
    plt.show()