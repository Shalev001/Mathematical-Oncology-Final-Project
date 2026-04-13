import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ============================================================
# 1) Load checkpoint first
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = torch.load("trained_pinn_model.pt", map_location=device)
#checkpoint = torch.load("trained_pinn_model.pt", map_location=device)

STATE_NAMES = checkpoint["state_names"]
DEFAULT_PARAMS = checkpoint["default_params"]
DEFAULT_Y0 = checkpoint["default_y0"]
LEARNABLE_PARAMS = checkpoint["learnable_params"]

IDX = {name: i for i, name in enumerate(STATE_NAMES)}


# ============================================================
# 2) Utilities copied/redefined so script is self-contained
# ============================================================
def _safe_name(name: str) -> str:
    return (
        name.replace(":", "__COLON__")
            .replace("-", "__DASH__")
            .replace(" ", "__SPACE__")
            .replace("/", "__SLASH__")
            .replace(".", "__DOT__")
    )


def make_raw_y0(device=None, dtype=torch.float32) -> torch.Tensor:
    y0 = torch.zeros(len(STATE_NAMES), dtype=dtype, device=device)
    for k, v in DEFAULT_Y0.items():
        y0[IDX[k]] = float(v)
    return y0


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

        for name, value in param_dict.items():
            v = float(value)

            if name in self.learnable_names:
                init_val = 1.0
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


def derive_params(params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    p = dict(params)
    drug = p["drug"]
    ec50 = p["EC50_unit"]

    one = torch.tensor(1.0, dtype=drug.dtype, device=drug.device)
    zero = torch.tensor(0.0, dtype=drug.dtype, device=drug.device)

    def inhibited_rate(base_name, emax_name, logec50_name):
        base = p[base_name]
        emax = p[emax_name]
        logec50 = p[logec50_name]
        frac = torch.minimum(one, emax) * drug / (torch.exp(logec50) * ec50 + drug + 1e-12)
        return base * (one - frac)

    p["kpro_MPP"] = inhibited_rate("kpro_MPP_0", "Emax_drug_MPP", "log_EC50_MPP")
    p["kpro_HSC"] = inhibited_rate("kpro_HSC_0", "Emax_drug_HSC", "log_EC50_HSC")
    p["kpro_GMP"] = inhibited_rate("kpro_GMP_0", "Emax_drug_GMP", "log_EC50_GMP")
    p["kpro_ErythroidI"] = inhibited_rate("kpro_ErythroidI_0", "Emax_drug_ErythroidI", "log_EC50_ErythroidI")
    p["kpro_ErythroidII"] = inhibited_rate("kpro_ErythroidII_0", "Emax_drug_ErythroidII", "log_EC50_ErythroidII")
    p["kpro_MK"] = inhibited_rate("kpro_MK_0", "Emax_drug_MK", "log_EC50_MK")
    p["kpro_MonoP"] = inhibited_rate("kpro_MonoP_0", "Emax_drug_MonoP", "log_EC50_MonoP")
    p["kpro_Mono"] = inhibited_rate("kpro_Mono_0", "Emax_drug_Mono", "log_EC50_Mono")
    p["kpro_GranP"] = inhibited_rate("kpro_GranP_0", "Emax_drug_GranP", "log_EC50_GranP")
    p["kpro_Gran"] = inhibited_rate("kpro_Gran_0", "Emax_drug_Gran", "log_EC50_Gran")
    p["kpro_Neut"] = inhibited_rate("kpro_Neut_0", "Emax_drug_Neut", "log_EC50_Neut")
    p["kpro_B"] = inhibited_rate("kpro_B_0", "Emax_drug_B", "log_EC50_B")

    def cellkill(emax_name):
        return torch.maximum(zero, p[emax_name] - one) * p["one_over_day"]

    p["Emax_cellkill_B"] = cellkill("Emax_drug_B")
    p["Emax_cellkill_ErythroidI"] = cellkill("Emax_drug_ErythroidI")
    p["Emax_cellkill_ErythroidII"] = cellkill("Emax_drug_ErythroidII")
    p["Emax_cellkill_GMP"] = cellkill("Emax_drug_GMP")
    p["Emax_cellkill_Gran"] = cellkill("Emax_drug_Gran")
    p["Emax_cellkill_GranP"] = cellkill("Emax_drug_GranP")
    p["Emax_cellkill_HSC"] = cellkill("Emax_drug_HSC")
    p["Emax_cellkill_LymP"] = cellkill("Emax_drug_LymP")
    p["Emax_cellkill_MK"] = cellkill("Emax_drug_MK")
    p["Emax_cellkill_Mono"] = cellkill("Emax_drug_Mono")
    p["Emax_cellkill_MonoP"] = cellkill("Emax_drug_MonoP")
    p["Emax_cellkill_MPP"] = cellkill("Emax_drug_MPP")
    p["Emax_cellkill_Neut"] = cellkill("Emax_drug_Neut")
    return p


def apply_initial_assignments_to_state(y0: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {"initNeutrophil": y0[IDX["Prolif:Neutrophil-lin"]].clone()}


def apply_event_at_time_threshold(
    y: torch.Tensor,
    params: Dict[str, torch.Tensor],
    init_assignments: Dict[str, torch.Tensor],
) -> torch.Tensor:
    y_new = y.clone()
    qf = params["QF_Neutrophil"]
    init_neut = init_assignments["initNeutrophil"]

    y_new[IDX["Quies:Neutrophil-lin"]] = qf * init_neut
    y_new[IDX["Prolif:Neutrophil-lin"]] = (1.0 - qf) * init_neut
    return y_new


def make_matlab_consistent_initial_states(device=None, dtype=torch.float32):
    y0_raw = make_raw_y0(device=device, dtype=dtype)
    init_assignments = apply_initial_assignments_to_state(y0_raw)
    param_dict = {k: torch.tensor(float(v), dtype=dtype, device=device) for k, v in DEFAULT_PARAMS.items()}
    y0_post_event = apply_event_at_time_threshold(y0_raw, param_dict, init_assignments)
    return y0_raw, y0_post_event, init_assignments


def rhs(t: torch.Tensor, y: torch.Tensor, raw_params: Dict[str, torch.Tensor]) -> torch.Tensor:
    p = derive_params(raw_params)

    lymp = y[:, IDX["Lymphoid prog"]:IDX["Lymphoid prog"] + 1]
    mono = y[:, IDX["Monocyte-lin"]:IDX["Monocyte-lin"] + 1]
    ery2 = y[:, IDX["Erythroid-lin II"]:IDX["Erythroid-lin II"] + 1]
    mk = y[:, IDX["MK-lin"]:IDX["MK-lin"] + 1]
    ery1 = y[:, IDX["Erythroid-lin I"]:IDX["Erythroid-lin I"] + 1]
    mpp = y[:, IDX["MPP"]:IDX["MPP"] + 1]
    hsc = y[:, IDX["Hematopoietic Stem Cell"]:IDX["Hematopoietic Stem Cell"] + 1]
    gmp = y[:, IDX["GMP"]:IDX["GMP"] + 1]
    monop = y[:, IDX["Monocyte prog"]:IDX["Monocyte prog"] + 1]
    b = y[:, IDX["B-lin"]:IDX["B-lin"] + 1]
    gran = y[:, IDX["Gran-lin"]:IDX["Gran-lin"] + 1]
    granp = y[:, IDX["Gran-lin prog"]:IDX["Gran-lin prog"] + 1]
    pneut = y[:, IDX["Prolif:Neutrophil-lin"]:IDX["Prolif:Neutrophil-lin"] + 1]
    qneut = y[:, IDX["Quies:Neutrophil-lin"]:IDX["Quies:Neutrophil-lin"] + 1]

    drug = p["drug"]
    ec50 = p["EC50_unit"]
    zero = torch.tensor(0.0, dtype=y.dtype, device=y.device)
    one = torch.tensor(1.0, dtype=y.dtype, device=y.device)

    def kill_rate(cellkill_name, logec50_name, x, include_kdeath=False):
        base = p["kDeath"] if include_kdeath else zero
        return (base + (p[cellkill_name] * drug) / (drug + ec50 * torch.exp(p[logec50_name]) + 1e-12)) * x

    v1  = p["kpro_HSC"] * hsc
    v2  = p["kpro_HSC"] * (one - p["renewal_HSC"]) * hsc
    v3  = p["kpro_MPP"] * mpp
    v4  = p["kbranch_GMP"] * p["kpro_MPP"] * (one - p["renewal_MPP"]) * mpp
    v5  = torch.maximum(zero, one - p["kbranch_Erythroid"] - p["kbranch_MK"] - p["kbranch_GMP"]) * p["kpro_MPP"] * (one - p["renewal_MPP"]) * mpp
    v6  = p["kbranch_Mono"] * p["kpro_GMP"] * (one - p["renewal_GMP"]) * gmp
    v7  = p["kpro_MonoP"] * (one - p["renewal_MonoP"]) * monop
    v8  = p["kpro_GranP"] * (one - p["renewal_GranP"]) * granp
    v9  = p["kpro_ErythroidI"] * (one - p["renewal_ErythroidI"]) * ery1
    v10 = p["kbranch_MK"] * p["kpro_MPP"] * (one - p["renewal_MPP"]) * mpp
    v11 = p["kbranch_Erythroid"] * p["kpro_MPP"] * (one - p["renewal_MPP"]) * mpp
    v12 = p["kdiff_lym"] * lymp
    v13 = p["kpro_GMP"] * gmp
    v14 = p["kpro_MonoP"] * monop
    v15 = p["kpro_MK"] * mk
    v16 = p["kpro_ErythroidI"] * ery1
    v17 = p["kpro_ErythroidII"] * ery2
    v18 = p["kpro_Gran"] * gran
    v19 = p["kpro_Mono"] * mono
    v20 = p["kpro_Gran"] * (one - p["renewal_Gran"]) * gran
    v21 = (one - p["kbranch_Mono"]) * p["kpro_GMP"] * (one - p["renewal_GMP"]) * gmp
    v22 = p["kpro_GranP"] * granp
    v23 = p["kpro_B"] * b
    v24 = p["kpro_Neut"] * pneut

    k25 = kill_rate("Emax_cellkill_ErythroidII", "log_EC50_ErythroidII", ery2, include_kdeath=True)
    k26 = kill_rate("Emax_cellkill_MK", "log_EC50_MK", mk, include_kdeath=True)
    k27 = kill_rate("Emax_cellkill_Mono", "log_EC50_Mono", mono, include_kdeath=True)
    k28 = kill_rate("Emax_cellkill_Neut", "log_EC50_Neut", pneut, include_kdeath=True)
    k29 = kill_rate("Emax_cellkill_B", "log_EC50_B", b, include_kdeath=True)
    k30 = kill_rate("Emax_cellkill_Neut", "log_EC50_Neut", qneut, include_kdeath=True)
    k31 = kill_rate("Emax_cellkill_ErythroidI", "log_EC50_ErythroidI", ery1, include_kdeath=False)
    k32 = kill_rate("Emax_cellkill_MPP", "log_EC50_MPP", mpp, include_kdeath=False)
    k33 = kill_rate("Emax_cellkill_HSC", "log_EC50_HSC", hsc, include_kdeath=False)
    k34 = kill_rate("Emax_cellkill_MonoP", "log_EC50_MonoP", monop, include_kdeath=False)
    k35 = kill_rate("Emax_cellkill_GMP", "log_EC50_GMP", gmp, include_kdeath=False)
    k36 = kill_rate("Emax_cellkill_GranP", "log_EC50_GranP", granp, include_kdeath=False)
    k37 = kill_rate("Emax_cellkill_Gran", "log_EC50_Gran", gran, include_kdeath=False)
    k38 = kill_rate("Emax_cellkill_LymP", "log_EC50_LymP", lymp, include_kdeath=False)

    dydt = torch.zeros_like(y)
    dydt[:, [IDX["Lymphoid prog"]]] = 2.0 * v5 - v12 - k38
    dydt[:, [IDX["Monocyte-lin"]]] = 2.0 * v7 + v19 - k27
    dydt[:, [IDX["Erythroid-lin II"]]] = 2.0 * v9 + v17 - k25
    dydt[:, [IDX["MK-lin"]]] = 2.0 * v10 + v15 - k26
    dydt[:, [IDX["Erythroid-lin I"]]] = 2.0 * v11 + v16 - 2.0 * v9 - k31
    dydt[:, [IDX["MPP"]]] = 2.0 * v2 + v3 - 2.0 * v4 - 2.0 * v5 - 2.0 * v10 - 2.0 * v11 - k32
    dydt[:, [IDX["Hematopoietic Stem Cell"]]] = v1 - 2.0 * v2 - k33
    dydt[:, [IDX["GMP"]]] = 2.0 * v4 + v13 - 2.0 * v6 - 2.0 * v21 - k35
    dydt[:, [IDX["Monocyte prog"]]] = 2.0 * v6 + v14 - 2.0 * v7 - k34
    dydt[:, [IDX["B-lin"]]] = v12 + v23 - k29
    dydt[:, [IDX["Gran-lin"]]] = 2.0 * v8 + v18 - 2.0 * v20 - k37
    dydt[:, [IDX["Gran-lin prog"]]] = 2.0 * v21 + v22 - 2.0 * v8 - k36
    dydt[:, [IDX["Prolif:Neutrophil-lin"]]] = 2.0 * v20 + v24 - k28
    dydt[:, [IDX["Quies:Neutrophil-lin"]]] = -k30
    dydt[:, [IDX["totalDeadCells"]]] = (
        k25 + k26 + k27 + k28 + k29 + k30 + k31 + k32 + k33 + k34 + k35 + k36 + k37 + k38
    )
    return dydt


def rk4_integrate(
    y0: torch.Tensor,
    t_eval: torch.Tensor,
    params: Dict[str, torch.Tensor],
) -> torch.Tensor:
    ys = [y0]
    y = y0.clone()

    for i in range(len(t_eval) - 1):
        t0 = t_eval[i]
        t1 = t_eval[i + 1]
        dt = t1 - t0

        y_in = y.unsqueeze(0)

        k1 = rhs(t0.reshape(1, 1), y_in, params).squeeze(0)
        k2 = rhs((t0 + 0.5 * dt).reshape(1, 1), (y + 0.5 * dt * k1).unsqueeze(0), params).squeeze(0)
        k3 = rhs((t0 + 0.5 * dt).reshape(1, 1), (y + 0.5 * dt * k2).unsqueeze(0), params).squeeze(0)
        k4 = rhs(t1.reshape(1, 1), (y + dt * k3).unsqueeze(0), params).squeeze(0)

        y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        ys.append(y)

    return torch.stack(ys, dim=0)


def interpolate_solution(
    t_src: torch.Tensor,
    y_src: torch.Tensor,
    t_query: torch.Tensor,
) -> torch.Tensor:
    idx = torch.searchsorted(t_src, t_query, right=True) - 1
    idx = torch.clamp(idx, 0, len(t_src) - 2)

    t0 = t_src[idx]
    t1 = t_src[idx + 1]
    y0 = y_src[idx]
    y1 = y_src[idx + 1]

    w = ((t_query - t0) / (t1 - t0 + 1e-12)).unsqueeze(1)
    return (1.0 - w) * y0 + w * y1


def make_synthetic_data(
    num_points: int,
    t_start: float,
    t_end: float,
    device=None,
    dtype=torch.float32,
    sim_dt: float = 1e-3,
):
    _, y0_post_event, _ = make_matlab_consistent_initial_states(device=device, dtype=dtype)

    n_fine = int(torch.ceil(torch.tensor((t_end - t_start) / sim_dt)).item()) + 1
    t_fine = torch.linspace(t_start, t_end, n_fine, device=device, dtype=dtype)
    t_data = torch.linspace(t_start, t_end, num_points, device=device, dtype=dtype)

    params = {k: torch.tensor(float(v), device=device, dtype=dtype) for k, v in DEFAULT_PARAMS.items()}
    y_fine = rk4_integrate(y0_post_event, t_fine, params)
    y_data = interpolate_solution(t_fine, y_fine, t_data)

    return t_data.reshape(-1, 1), y_data


class PINN(nn.Module):
    def __init__(self, hidden_dim=128, n_hidden=2, out_dim=len(STATE_NAMES), out_multiple = torch.ones(len(STATE_NAMES))):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(n_hidden):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, out_dim)]
        self.net = nn.Sequential(*layers)

        self.out_multiple = out_multiple

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)*self.out_multiple


# ============================================================
# 3) Rebuild model from checkpoint
# ============================================================
model = PINN(
    hidden_dim=checkpoint["hidden_dim"],
    n_hidden=2,#checkpoint["n_hidden"],
    out_dim=checkpoint["out_dim"],
    out_multiple=checkpoint["out_multiple"],
).to(device)

param_module = PositiveParameterSet(
    param_dict=DEFAULT_PARAMS,
    learnable_params=LEARNABLE_PARAMS,
    seed=None,
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
param_module.load_state_dict(checkpoint["param_module_state_dict"])
model.eval()


# ============================================================
# 4) Recreate true trajectory and predict
# ============================================================
t_data, y_true = checkpoint["t_data"], checkpoint["y_data"]

with torch.no_grad():
    y_pred = model(t_data)

t_np = t_data.detach().cpu().numpy().squeeze()
y_true_np = y_true.detach().cpu().numpy()
y_pred_np = y_pred.detach().cpu().numpy()

print(checkpoint["out_multiple"])

# ============================================================
# 4a) Compare learned parameters to true parameters
# ============================================================
learned_param_dict = {
    name: float(param_module.as_dict()[name].detach().cpu())
    for name in LEARNABLE_PARAMS
}

true_param_dict = {
    name: float(DEFAULT_PARAMS[name])
    for name in LEARNABLE_PARAMS
}

param_names = LEARNABLE_PARAMS
true_vals = [true_param_dict[name] for name in param_names]
learned_vals = [learned_param_dict[name] for name in param_names]

# Print a small table
print("\nParameter comparison:")
print(f"{'Parameter':<25} {'True':>15} {'Learned':>15} {'RelErr':>15}")
for name, tv, lv in zip(param_names, true_vals, learned_vals):
    rel_err = abs(lv - tv) / (abs(tv) + 1e-12)
    print(f"{name:<25} {tv:>15.6g} {lv:>15.6g} {rel_err:>15.6g}")

# Scatter plot: ideal recovery lies on y=x
plt.figure(figsize=(6, 6))
plt.plot(true_vals, learned_vals, "o")
vmin = min(true_vals + learned_vals)
vmax = max(true_vals + learned_vals)
plt.plot([vmin, vmax], [vmin, vmax], "--")
plt.xlabel("True parameter value")
plt.ylabel("Learned parameter value")
plt.title("Recovered vs true parameters")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Recovered vs true parameters.png")
plt.show()

# Bar plot on log scale for easier visual comparison
x = range(len(param_names))
width = 0.4

plt.figure(figsize=(max(12, 0.45 * len(param_names)), 5))
plt.bar([i - width/2 for i in x], true_vals, width=width, label="True")
plt.bar([i + width/2 for i in x], learned_vals, width=width, label="Learned")
plt.yscale("log")
plt.xticks(list(x), param_names, rotation=90)
plt.ylabel("Parameter value")
plt.title("True vs learned parameters")
plt.legend()
plt.tight_layout()
plt.savefig("True vs learned parameters.png")
plt.show()

rel_errors = [
    abs(lv - tv) / (abs(tv) + 1e-12)
    for tv, lv in zip(true_vals, learned_vals)
]

plt.figure(figsize=(max(12, 0.45 * len(param_names)), 4))
plt.bar(range(len(param_names)), rel_errors)
plt.yscale("log")
plt.xticks(range(len(param_names)), param_names, rotation=90)
plt.ylabel("Relative error")
plt.title("Relative error of recovered parameters")
plt.tight_layout()
plt.savefig("Relative error of recovered parameters.png")
plt.show()

# ============================================================
# 4b) Simulate trajectory using inferred parameters
# ============================================================
with torch.no_grad():
    # same initial condition used to generate the true synthetic trajectory
    _, y0_post_event, _ = make_matlab_consistent_initial_states(device=device, dtype=torch.float32)

    learned_params_tensor_dict = {
        name: tensor.detach()
        for name, tensor in param_module.as_dict().items()
    }

    # simulate on the same time grid as the data / PINN prediction
    t_eval = t_data.squeeze()
    y_inferred = rk4_integrate(y0_post_event, t_eval, learned_params_tensor_dict)

y_inferred_np = y_inferred.detach().cpu().numpy()

# ============================================================
# 5) Plot
# ============================================================
n_states = len(STATE_NAMES)
ncols = 3
nrows = math.ceil(n_states / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
axes = axes.flatten()

for i, state_name in enumerate(STATE_NAMES):
    axes[i].plot(t_np, y_true_np[:, i], "o-", label="True")
    axes[i].plot(t_np, y_pred_np[:, i], "--", label="Predicted")
    axes[i].set_title(state_name)
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Value")
    axes[i].legend()

for j in range(n_states, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
#plt.savefig("Relative error of recovered parameters.png")
plt.show()

# ============================================================
# Plot: true vs PINN vs inferred-parameter simulation
# ============================================================

fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
axes = axes.flatten()

for i, state_name in enumerate(STATE_NAMES):
    axes[i].plot(t_np, y_true_np[:, i], "o-", label="True solution")
    axes[i].plot(t_np, y_pred_np[:, i], "--", label="PINN prediction")
    axes[i].plot(t_np, y_inferred_np[:, i], "-", label="ODE with inferred params")
    axes[i].set_title(state_name)
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Value")
    axes[i].legend()

for j in range(n_states, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("true vs PINN vs inferred-parameter simulation.png")
plt.show()

fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
axes = axes.flatten()

for i, state_name in enumerate(STATE_NAMES):
    axes[i].plot(t_np, y_true_np[:, i], "o-", label="True solution")
    axes[i].plot(t_np, y_pred_np[:, i], "--", label="PINN prediction")
    axes[i].plot(t_np, y_inferred_np[:, i], "-", label="ODE with inferred params")
    axes[i].set_title(state_name)
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Value")
    axes[i].set_yscale('log')
    axes[i].legend()

for j in range(n_states, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("log true vs PINN vs inferred-parameter simulation.png")
plt.show()