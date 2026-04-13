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


UNIT_INTERVAL_PARAMS = {
    "renewal_HSC",
    "renewal_MPP",
    "renewal_GMP",
    "renewal_ErythroidI",
    "renewal_Gran",
    "renewal_MonoP",
    "renewal_GranP",
    "renewal_Mono",
    "QF_Neutrophil",
}


class ConstrainedParameterSet(nn.Module):
    def __init__(
        self,
        param_dict: Dict[str, float],
        learnable_params: List[str],
        seed: Optional[int] = 0,
        positive_raw_scale: float = 1.0,
        unit_raw_scale: float = 1.0,
        branch_raw_scale: float = 1.0,
    ):
        super().__init__()
        self.learnable_names = set(learnable_params)
        self.name_to_buffer = {}
        self.learnable_kinds = {}

        if seed is not None:
            torch.manual_seed(seed)

        branch_names = ["kbranch_MK", "kbranch_GMP", "kbranch_Erythroid"]
        self.branch_learned = any(name in self.learnable_names for name in branch_names)

        if self.branch_learned:
            raw_logits = branch_raw_scale * torch.randn(4, dtype=torch.float32)
            self.register_parameter("BRANCH_GROUP__raw", nn.Parameter(raw_logits))

        for name, value in param_dict.items():
            if name in branch_names and self.branch_learned:
                continue

            v = float(value)

            if name in self.learnable_names:
                if name in UNIT_INTERVAL_PARAMS:
                    raw = unit_raw_scale * torch.randn((), dtype=torch.float32)
                    self.learnable_kinds[name] = "unit_interval"
                else:
                    raw = positive_raw_scale * torch.randn((), dtype=torch.float32)
                    self.learnable_kinds[name] = "positive"

                self.register_parameter(
                    f"{_safe_name(name)}__raw",
                    nn.Parameter(raw)
                )
            else:
                buf_name = f"{_safe_name(name)}__buf"
                self.register_buffer(buf_name, torch.tensor(v, dtype=torch.float32))
                self.name_to_buffer[name] = buf_name

    def _get_branch_probs(self) -> torch.Tensor:
        logits = getattr(self, "BRANCH_GROUP__raw")
        return torch.softmax(logits, dim=0)

    def get(self, name: str) -> torch.Tensor:
        if self.branch_learned:
            probs = self._get_branch_probs()
            if name == "kbranch_MK":
                return probs[0]
            if name == "kbranch_GMP":
                return probs[1]
            if name == "kbranch_Erythroid":
                return probs[2]

        if name in self.learnable_names:
            raw = getattr(self, f"{_safe_name(name)}__raw")
            kind = self.learnable_kinds[name]

            if kind == "positive":
                return F.softplus(raw)
            if kind == "unit_interval":
                return torch.sigmoid(raw)

            raise ValueError(f"Unknown parameter kind for {name}: {kind}")

        return getattr(self, self.name_to_buffer[name])

    def as_dict(self) -> Dict[str, torch.Tensor]:
        out = {}
        for name in DEFAULT_PARAMS.keys():
            out[name] = self.get(name)
        return out


def simulate_with_param_module(
    param_module: nn.Module,
    t_eval: torch.Tensor,
    y0: torch.Tensor,
) -> torch.Tensor:
    params = param_module.as_dict()
    y_pred = rk4_integrate(y0, t_eval, params)
    return y_pred


def simulate_true_solution(
    t_eval: torch.Tensor,
    y0: torch.Tensor,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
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
    y_pred = simulate_with_param_module(param_module, t_eval, y0)

    if state_weights is None:
        loss = torch.mean((y_pred - y_true) ** 2)
    else:
        w = state_weights.reshape(1, -1)
        loss = torch.mean(((y_pred - y_true) / (w + 1e-12)) ** 2)

    info = {
        "mse": float(loss.detach().cpu()),
    }
    return loss, info, y_pred


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    torch.manual_seed(0)
    np.random.seed(0)

    checkpoint_path = "param_module_constrained_lbfgs.pt"

    t_start = 0.01
    t_end = 10.0
    num_time_points = 200

    lbfgs_steps = 20
    lbfgs_lr = 1.0

    # ------------------------------------------------------------
    # Initial condition and time grid
    # ------------------------------------------------------------
    _, y0_post_event, _ = make_matlab_consistent_initial_states(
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
    # True trajectory
    # ------------------------------------------------------------
    with torch.no_grad():
        y_true = simulate_true_solution(
            t_eval=t_eval,
            y0=y0_post_event,
            device=device,
            dtype=dtype,
        )

    state_scales = torch.max(torch.abs(y_true), dim=0).values
    state_scales = torch.clamp(state_scales, min=1.0)

    # ------------------------------------------------------------
    # Rebuild constrained module and load saved parameters
    # ------------------------------------------------------------
    param_module = ConstrainedParameterSet(
        DEFAULT_PARAMS,
        LEARNABLE_PARAMS,
        seed=0,
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    param_module.load_state_dict(state_dict)
    param_module.train()

    print("\nLoaded parameter values:")
    with torch.no_grad():
        current_params = param_module.as_dict()
        for name in LEARNABLE_PARAMS:
            print(f"{name}: {float(current_params[name].detach().cpu()):.6g}")

    # ------------------------------------------------------------
    # LBFGS optimizer
    # ------------------------------------------------------------
    optimizer = torch.optim.LBFGS(
        param_module.parameters(),
        lr=lbfgs_lr,
        max_iter=20,
        max_eval=25,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=5,
        line_search_fn="strong_wolfe",
    )

    loss_history = []
    param_history = []

    # ------------------------------------------------------------
    # Resume optimization with LBFGS
    # ------------------------------------------------------------
    for step in range(lbfgs_steps):
        def closure():
            optimizer.zero_grad()

            loss, _, _ = parameter_trajectory_loss(
                param_module=param_module,
                t_eval=t_eval,
                y0=y0_post_event,
                y_true=y_true,
                state_weights=state_scales,
            )

            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            current_loss, _, y_fit = parameter_trajectory_loss(
                param_module=param_module,
                t_eval=t_eval,
                y0=y0_post_event,
                y_true=y_true,
                state_weights=state_scales,
            )

            loss_history.append(float(current_loss.detach().cpu()))

            current_dict = param_module.as_dict()
            param_history.append([
                float(current_dict[name].detach().cpu())
                for name in LEARNABLE_PARAMS
            ])

        print(f"LBFGS step {step:5d} | mse = {loss_history[-1]:.6e}")

    # ------------------------------------------------------------
    # Final recovered parameters
    # ------------------------------------------------------------
    with torch.no_grad():
        recovered_params = {
            name: float(param_module.as_dict()[name].detach().cpu())
            for name in LEARNABLE_PARAMS
        }

    true_params = {
        name: float(DEFAULT_PARAMS[name])
        for name in LEARNABLE_PARAMS
    }

    print("\nRecovered vs true parameters after LBFGS:")
    print(f"{'Parameter':<25} {'True':>15} {'Recovered':>15} {'RelErr':>15}")
    for name in LEARNABLE_PARAMS:
        tv = true_params[name]
        rv = recovered_params[name]
        rel_err = abs(rv - tv) / (abs(tv) + 1e-12)
        print(f"{name:<25} {tv:>15.6g} {rv:>15.6g} {rel_err:>15.6g}")

    # ------------------------------------------------------------
    # Final fitted trajectory
    # ------------------------------------------------------------
    with torch.no_grad():
        y_fit = simulate_with_param_module(param_module, t_eval, y0_post_event)

    # ------------------------------------------------------------
    # Save resumed parameters
    # ------------------------------------------------------------
    torch.save(param_module.state_dict(), "param_module_constrained_lbfgs.pt")

    # ------------------------------------------------------------
    # Save histories
    # ------------------------------------------------------------
    loss_history = np.array(loss_history, dtype=float)
    param_history = np.array(param_history, dtype=float)

    np.savetxt("LossHistory_constrained_lbfgs.csv", loss_history, delimiter=",", fmt="%.8e")
    np.savetxt("ParamHistory_constrained_lbfgs.csv", param_history, delimiter=",", fmt="%.8e")

    # ------------------------------------------------------------
    # Plot loss history
    # ------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.yscale("log")
    plt.xlabel("LBFGS step")
    plt.ylabel("Trajectory MSE")
    plt.title("LBFGS resumed loss history")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # Plot all states on one graph
    # ------------------------------------------------------------
    t_np = t_eval.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    y_fit_np = y_fit.detach().cpu().numpy()
    eps = 1e-8

    plt.figure(figsize=(12, 8))
    for j in range(y_true_np.shape[1]):
        state_name = STATE_NAMES[j]

        plt.plot(
            t_np,
            y_true_np[:, j],
            linewidth=1.2,
            label=f"{state_name} (true)" if j < 5 else None
        )
        plt.plot(
            t_np,
            y_fit_np[:, j],
            "--",
            linewidth=1.2,
            label=f"{state_name} (recovered)" if j < 5 else None
        )

    plt.xlabel("Time")
    plt.ylabel("State value")
    plt.title("All states: true vs recovered trajectories after LBFGS")
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # Log-scale version
    # ------------------------------------------------------------
    plt.figure(figsize=(12, 8))
    for j in range(y_true_np.shape[1]):
        state_name = STATE_NAMES[j]

        plt.plot(
            t_np,
            np.maximum(y_true_np[:, j], eps),
            linewidth=1.2,
            label=f"{state_name} (true)" if j < 5 else None
        )
        plt.plot(
            t_np,
            np.maximum(y_fit_np[:, j], eps),
            "--",
            linewidth=1.2,
            label=f"{state_name} (recovered)" if j < 5 else None
        )

    plt.yscale("log")
    plt.xlabel("Time")
    plt.ylabel("State value (log scale)")
    plt.title("All states: true vs recovered trajectories after LBFGS (log scale)")
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # Parameter bar plot
    # ------------------------------------------------------------
    param_names = LEARNABLE_PARAMS
    true_vals = np.array([true_params[name] for name in param_names], dtype=float)
    rec_vals = np.array([recovered_params[name] for name in param_names], dtype=float)

    x = np.arange(len(param_names))
    width = 0.38

    plt.figure(figsize=(14, 5))
    plt.bar(x - width / 2, np.maximum(true_vals, eps), width, label="True")
    plt.bar(x + width / 2, np.maximum(rec_vals, eps), width, label="Recovered")
    plt.yscale("log")
    plt.xticks(x, param_names, rotation=90)
    plt.ylabel("Parameter value")
    plt.title("Recovered vs true parameters after LBFGS")
    plt.legend()
    plt.tight_layout()
    plt.show()