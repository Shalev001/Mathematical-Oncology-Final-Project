import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from FinalProject2 import (
    STATE_NAMES,
    IDX,
    DEFAULT_PARAMS,
    rk4_integrate,
    make_matlab_consistent_initial_states,
    LEARNABLE_PARAMS,
)

# ============================================================
# 1) Settings
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32

param_checkpoint_path = "param_module_constrained_lbfgs.pt"

t_start = 0.01
t_end = 10.0
num_time_points = 200


# ============================================================
# 2) Constrained parameter module
# ============================================================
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


# ============================================================
# 3) Simulation helpers
# ============================================================
def simulate_true_solution(t_eval, y0):
    true_params = {
        k: torch.tensor(float(v), device=device, dtype=dtype)
        for k, v in DEFAULT_PARAMS.items()
    }
    return rk4_integrate(y0, t_eval, true_params)


def simulate_with_param_module(param_module, t_eval, y0):
    params = param_module.as_dict()
    return rk4_integrate(y0, t_eval, params)


# ============================================================
# 4) Load recovered parameters
# ============================================================
param_module = ConstrainedParameterSet(
    DEFAULT_PARAMS,
    LEARNABLE_PARAMS,
    seed=0,
).to(device)

state_dict = torch.load(param_checkpoint_path, map_location=device)
param_module.load_state_dict(state_dict)
param_module.eval()


# ============================================================
# 5) Simulate true and recovered trajectories
# ============================================================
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

with torch.no_grad():
    y_true = simulate_true_solution(t_eval, y0_post_event)
    y_fit = simulate_with_param_module(param_module, t_eval, y0_post_event)

t_np = t_eval.detach().cpu().numpy()
y_true_np = y_true.detach().cpu().numpy()
y_fit_np = y_fit.detach().cpu().numpy()

eps = 1e-8


# ============================================================
# 6) Print recovered vs true learnable parameters
# ============================================================
recovered_params = {
    name: float(param_module.as_dict()[name].detach().cpu())
    for name in LEARNABLE_PARAMS
}
true_params = {
    name: float(DEFAULT_PARAMS[name])
    for name in LEARNABLE_PARAMS
}

print("\nRecovered vs true parameters:")
print(f"{'Parameter':<25} {'True':>15} {'Recovered':>15} {'RelErr':>15}")
for name in LEARNABLE_PARAMS:
    tv = true_params[name]
    rv = recovered_params[name]
    rel_err = abs(rv - tv) / (abs(tv) + 1e-12)
    print(f"{name:<25} {tv:>15.6g} {rv:>15.6g} {rel_err:>15.6g}")


# ============================================================
# 7) Plot: all states on one graph
# ============================================================
plt.figure(figsize=(14, 9))

for j in range(len(STATE_NAMES)):
    plt.plot(
        t_np,
        y_true_np[:, j],
        linewidth=1.2,
        label=f"{STATE_NAMES[j]} (true)" if j < 4 else None,
    )
    plt.plot(
        t_np,
        y_fit_np[:, j],
        "--",
        linewidth=1.2,
        label=f"{STATE_NAMES[j]} (recovered)" if j < 4 else None,
    )

plt.xlabel("Time")
plt.ylabel("State value")
plt.title("All states: true vs recovered trajectories")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("all_states_true_vs_recovered.png", dpi=200)
plt.show()


# ============================================================
# 8) Plot: all states on one graph, log scale
# ============================================================
plt.figure(figsize=(14, 9))

for j in range(len(STATE_NAMES)):
    plt.plot(
        t_np,
        np.maximum(y_true_np[:, j], eps),
        linewidth=1.2,
        label=f"{STATE_NAMES[j]} (true)" if j < 4 else None,
    )
    plt.plot(
        t_np,
        np.maximum(y_fit_np[:, j], eps),
        "--",
        linewidth=1.2,
        label=f"{STATE_NAMES[j]} (recovered)" if j < 4 else None,
    )

plt.yscale("log")
plt.xlabel("Time")
plt.ylabel("State value (log scale)")
plt.title("All states: true vs recovered trajectories (log scale)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("all_states_true_vs_recovered_log.png", dpi=200)
plt.show()


# ============================================================
# 9) Plot: state-by-state comparison
# ============================================================
n_states = len(STATE_NAMES)
ncols = 3
nrows = math.ceil(n_states / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
axes = axes.flatten()

for i, state_name in enumerate(STATE_NAMES):
    axes[i].plot(t_np, y_true_np[:, i], label="True")
    axes[i].plot(t_np, y_fit_np[:, i], "--", label="Recovered")
    axes[i].set_title(state_name)
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Value")
    axes[i].grid(True, linestyle="--", alpha=0.5)
    axes[i].legend()

for j in range(n_states, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("state_by_state_true_vs_recovered.png", dpi=200)
plt.show()


# ============================================================
# 10) Plot: state-by-state comparison, log scale
# ============================================================
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
axes = axes.flatten()

for i, state_name in enumerate(STATE_NAMES):
    axes[i].plot(t_np, np.maximum(y_true_np[:, i], eps), label="True")
    axes[i].plot(t_np, np.maximum(y_fit_np[:, i], eps), "--", label="Recovered")
    axes[i].set_title(state_name)
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Value")
    axes[i].set_yscale("log")
    axes[i].grid(True, linestyle="--", alpha=0.5)
    axes[i].legend()

for j in range(n_states, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("state_by_state_true_vs_recovered_log.png", dpi=200)
plt.show()


# ============================================================
# 11) Plot: recovered vs true parameters
# ============================================================
param_names = LEARNABLE_PARAMS
true_vals = np.array([true_params[name] for name in param_names], dtype=float)
rec_vals = np.array([recovered_params[name] for name in param_names], dtype=float)

x = np.arange(len(param_names))
width = 0.38

plt.figure(figsize=(max(14, 0.45 * len(param_names)), 6))
plt.bar(x - width / 2, np.maximum(true_vals, eps), width, label="True")
plt.bar(x + width / 2, np.maximum(rec_vals, eps), width, label="Recovered")
plt.yscale("log")
plt.xticks(x, param_names, rotation=90)
plt.ylabel("Parameter value")
plt.title("Recovered vs true parameters")
plt.legend()
plt.tight_layout()
plt.savefig("recovered_vs_true_parameters.png", dpi=200)
plt.show()


# ============================================================
# 12) Plot: relative parameter error
# ============================================================
rel_errors = np.abs(rec_vals - true_vals) / (np.abs(true_vals) + 1e-12)

plt.figure(figsize=(max(14, 0.45 * len(param_names)), 5))
plt.bar(np.arange(len(param_names)), np.maximum(rel_errors, eps))
plt.yscale("log")
plt.xticks(np.arange(len(param_names)), param_names, rotation=90)
plt.ylabel("Relative error")
plt.title("Relative error of recovered parameters")
plt.tight_layout()
plt.savefig("relative_error_recovered_parameters.png", dpi=200)
plt.show()