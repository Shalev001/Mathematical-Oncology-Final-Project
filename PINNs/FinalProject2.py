import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import matplotlib.pyplot as plt


# ============================================================
# 1) State ordering
# ============================================================
STATE_NAMES = [
    "Lymphoid prog",
    "Monocyte-lin",
    "Erythroid-lin II",
    "MK-lin",
    "Erythroid-lin I",
    "MPP",
    "Hematopoietic Stem Cell",
    "GMP",
    "Monocyte prog",
    "B-lin",
    "Gran-lin",
    "Gran-lin prog",
    "Prolif:Neutrophil-lin",
    "Quies:Neutrophil-lin",
    "totalDeadCells",
]
IDX = {name: i for i, name in enumerate(STATE_NAMES)}


# ============================================================
# 2) Initial species values from the export
# ============================================================
DEFAULT_Y0 = {
    "Lymphoid prog": 562.67,
    "Monocyte-lin": 32.419,
    "Erythroid-lin II": 6.0643,
    "MK-lin": 11.616,
    "Erythroid-lin I": 497.83,
    "MPP": 487.71,
    "Hematopoietic Stem Cell": 275.67,
    "GMP": 754.3200000000001,
    "Monocyte prog": 86.607,
    "B-lin": 55.595,
    "Gran-lin": 251.64,
    "Gran-lin prog": 34.342,
    "Prolif:Neutrophil-lin": 154.07,
    "Quies:Neutrophil-lin": 0.0,
    "totalDeadCells": 875.55,
}


def make_raw_y0(device=None, dtype=torch.float32) -> torch.Tensor:
    y0 = torch.zeros(len(STATE_NAMES), dtype=dtype, device=device)
    for k, v in DEFAULT_Y0.items():
        y0[IDX[k]] = float(v)
    return y0


# ============================================================
# 3) Parameters
#    Missing-value placeholders are still included so the code runs.
# ============================================================
DEFAULT_PARAMS = {
    "drug": 0.0,

    "kpro_HSC": 5.2597,
    "renewal_HSC": 0.54755,
    "kpro_MPP": 5.4285,
    "renewal_MPP": 0.21625,
    "kbranch_MK": 0.021653,
    "kbranch_GMP": 0.30481,
    "kpro_GMP": 0.27694,
    "renewal_GMP": 0.47546,
    "kbranch_Mono": 0.46395,
    "kpro_MK": 1.072,
    "kpro_ErythroidI": 0.0077462,
    "kpro_ErythroidII": 1.9612,
    "renewal_ErythroidI": 0.33835,
    "kpro_Gran": 0.00011726,
    "renewal_Gran": 0.36766,
    "kpro_Neut": 2.6679,
    "kpro_Mono": 1.3532,
    "kbranch_Erythroid": 0.67317,
    "renewal_Mono": 0.26505,
    "kpro_MonoP": 0.15714,
    "renewal_MonoP": 0.41977,
    "kpro_GranP": 5.7012,
    "renewal_GranP": 0.49822,
    "kpro_B": 0.84171,
    "QF_Neutrophil": 0.99974,
    "kdiff_lym": 0.076318,
    "kDeath": 0.45887,

    "kpro_MPP_0": 5.4285,
    "kpro_HSC_0": 5.2597,
    "kpro_GMP_0": 0.27694,
    "kpro_ErythroidI_0": 0.0077462,
    "kpro_ErythroidII_0": 1.9612,
    "kpro_MK_0": 1.072,
    "kpro_MonoP_0": 0.15714,
    "kpro_Mono_0": 1.3532,
    "kpro_GranP_0": 5.7012,
    "kpro_Gran_0": 0.00011726,
    "kpro_Neut_0": 2.6679,
    "kpro_B_0": 0.84171,

    "Emax_drug_MPP": 0.0,
    "Emax_drug_HSC": 0.0,
    "Emax_drug_GMP": 0.0,
    "Emax_drug_ErythroidI": 0.0,
    "Emax_drug_ErythroidII": 0.0,
    "Emax_drug_MK": 0.0,
    "Emax_drug_MonoP": 0.0,
    "Emax_drug_Mono": 0.0,
    "Emax_drug_GranP": 0.0,
    "Emax_drug_Gran": 0.0,
    "Emax_drug_Neut": 0.0,
    "Emax_drug_B": 0.0,
    "Emax_drug_LymP": 0.0,

    "EC50_unit": 1.0,
    "log_EC50_MPP": 0.0,
    "log_EC50_HSC": 0.0,
    "log_EC50_GMP": 0.0,
    "log_EC50_ErythroidI": 0.0,
    "log_EC50_ErythroidII": 0.0,
    "log_EC50_MK": 0.0,
    "log_EC50_MonoP": 0.0,
    "log_EC50_Mono": 0.0,
    "log_EC50_GranP": 0.0,
    "log_EC50_Gran": 0.0,
    "log_EC50_Neut": 0.0,
    "log_EC50_B": 0.0,
    "log_EC50_LymP": 0.0,
    "one_over_day": 1.0,
}


# ============================================================
# 4) Learnable parameter container
#    Fixed parameters are registered as buffers for GPU support.
#    Learnable parameters are scrambled at initialization.
# ============================================================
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

        g = None
        if seed is not None:
            g = torch.Generator()
            g.manual_seed(seed)

        for name, value in param_dict.items():
            v = float(value)

            if name in self.learnable_names:
                init_val = 1.0

                # invert softplus so that softplus(raw) = 1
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


# ============================================================
# 5) Initial-assignment rules
# ============================================================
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


# ============================================================
# 6) Repeated-assignment outputs
# ============================================================
def derived_outputs(y: torch.Tensor) -> Dict[str, torch.Tensor]:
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
    dead = y[:, IDX["totalDeadCells"]:IDX["totalDeadCells"] + 1]

    neut_total = pneut + qneut
    total_viable = neut_total + lymp + mono + ery1 + ery2 + mk + granp + mpp + hsc + gmp + monop + b + gran
    viability = total_viable / (total_viable + dead + 1e-12)

    return {
        "Neutrophil-lin": neut_total,
        "totalViableCells": total_viable,
        "viability": viability,
    }


# ============================================================
# 7) MATLAB-consistent initialization logic
# ============================================================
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


# ============================================================
# 8) RHS from fluxes
# ============================================================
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


# ============================================================
# 9) Simple RK4 simulator for synthetic data
# ============================================================
def rk4_integrate(
    y0: torch.Tensor,
    t_eval: torch.Tensor,
    params: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    y0: (n_states,)
    t_eval: (N,) strictly increasing
    returns: (N, n_states)
    """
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
    """
    Piecewise linear interpolation of y_src(t_src) onto t_query.

    Parameters
    ----------
    t_src : (N,) tensor
        Source time grid, strictly increasing
    y_src : (N, d) tensor
        Source trajectory
    t_query : (M,) tensor
        Query time points

    Returns
    -------
    y_query : (M, d) tensor
        Interpolated values
    """
    if t_src.ndim != 1:
        raise ValueError("t_src must be 1D")
    if t_query.ndim != 1:
        raise ValueError("t_query must be 1D")
    if y_src.ndim != 2:
        raise ValueError("y_src must be 2D")

    # Find interval indices so that:
    # t_src[idx] <= t_query < t_src[idx+1]
    idx = torch.searchsorted(t_src, t_query, right=True) - 1
    idx = torch.clamp(idx, 0, len(t_src) - 2)

    t0 = t_src[idx]
    t1 = t_src[idx + 1]
    y0 = y_src[idx]
    y1 = y_src[idx + 1]

    w = ((t_query - t0) / (t1 - t0 + 1e-12)).unsqueeze(1)
    y_query = (1.0 - w) * y0 + w * y1
    return y_query

def make_synthetic_data(
    num_points: int,
    t_start: float,
    t_end: float,
    device=None,
    dtype=torch.float32,
    sim_dt: float = 1e-3,
):
    """
    Generate synthetic data by:
      1) integrating the system on a fine grid with step size sim_dt
      2) sampling the resulting trajectory at num_points evenly spaced times

    Returns
    -------
    t_data : (num_points, 1) tensor
        Coarse observation times
    y_data : (num_points, n_states) tensor
        Sampled synthetic observations
    """
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start.")
    if sim_dt <= 0:
        raise ValueError("sim_dt must be positive.")

    # Post-event initial condition
    _, y0_post_event, _ = make_matlab_consistent_initial_states(device=device, dtype=dtype)

    # Fine integration grid
    n_fine = int(torch.ceil(torch.tensor((t_end - t_start) / sim_dt)).item()) + 1
    t_fine = torch.linspace(t_start, t_end, n_fine, device=device, dtype=dtype)

    # Coarse observation grid
    t_data = torch.linspace(t_start, t_end, num_points, device=device, dtype=dtype)

    # Simulate on fine grid
    params = {k: torch.tensor(float(v), device=device, dtype=dtype) for k, v in DEFAULT_PARAMS.items()}
    y_fine = rk4_integrate(y0_post_event, t_fine, params)   # shape: (n_fine, n_states)

    # Sample from the fine-grid solution onto coarse times
    # Since t_data is evenly spaced and within [t_start, t_end], linear interpolation is easy.
    y_data = interpolate_solution(t_fine, y_fine, t_data)

    return t_data.reshape(-1, 1), y_data

# ============================================================
# 10) PINN network and derivative helper
# ============================================================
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


def time_derivative(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    cols = []
    for i in range(y.shape[1]):
        dyi_dt = torch.autograd.grad(
            y[:, i].sum(),
            t,
            create_graph=True,
            retain_graph=True,
        )[0]
        cols.append(dyi_dt)
    return torch.cat(cols, dim=1)


# ============================================================
# 11) PINN loss with actual data loss
# ============================================================
def pinn_loss(
    model: nn.Module,
    param_module: PositiveParameterSet,
    t_phys: torch.Tensor,
    t_data: Optional[torch.Tensor] = None,
    y_data: Optional[torch.Tensor] = None,
    observed_idx: Optional[List[int]] = None,
    t_ic: Optional[torch.Tensor] = None,
    y_ic: Optional[torch.Tensor] = None,
    lambda_phys: float = 1.0,
    lambda_data: float = 1.0,
    lambda_ic: float = 1.0,
):
    total = 0.0
    info = {}

    t_phys = t_phys.clone().detach().requires_grad_(True)
    y_phys = model(t_phys)
    dy_dt = time_derivative(y_phys, t_phys)
    params = param_module.as_dict()
    f = rhs(t_phys, y_phys, params)

    loss_phys = (((dy_dt - f)/model.out_multiple) ** 2).mean()
    total = total + lambda_phys * loss_phys
    info["loss_phys"] = float(loss_phys.detach())

    if t_data is not None and y_data is not None:
        y_pred = model(t_data)
        if observed_idx is not None:
            y_pred = y_pred[:, observed_idx]
        loss_data = (((y_pred - y_data)/model.out_multiple) ** 2).mean()
        total = total + lambda_data * loss_data
        info["loss_data"] = float(loss_data.detach())
    else:
        info["loss_data"] = 0.0

    if t_ic is not None and y_ic is not None:
        y0_pred = model(t_ic)
        loss_ic = (((y0_pred - y_ic)/model.out_multiple) ** 2).mean()
        total = total + lambda_ic * loss_ic
        info["loss_ic"] = float(loss_ic.detach())
    else:
        info["loss_ic"] = 0.0

    info["total"] = float(total.detach())
    return total, info


# ============================================================
# 12) Learnable parameters
#     QF_Neutrophil removed.
# ============================================================
LEARNABLE_PARAMS = [
    "kpro_HSC_0",
    "renewal_HSC",
    "kpro_MPP_0",
    "renewal_MPP",
    "kbranch_MK",
    "kbranch_GMP",
    "kpro_GMP_0",
    "renewal_GMP",
    "kbranch_Mono",
    "kpro_MK_0",
    "kpro_ErythroidI_0",
    "kpro_ErythroidII_0",
    "renewal_ErythroidI",
    "kpro_Gran_0",
    "renewal_Gran",
    "kpro_Neut_0",
    "kpro_Mono_0",
    "kbranch_Erythroid",
    #"renewal_Mono",
    "kpro_MonoP_0",
    "renewal_MonoP",
    "kpro_GranP_0",
    "renewal_GranP",
    "kpro_B_0",
    "kdiff_lym",
    "kDeath",
]


# ============================================================
# 13) Example usage
# ============================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # time setup
    t_start = 0.01
    t_end = 10.0
    num_data_points = 1000
    num_phys_points = 2000

    # build synthetic data from a fine-grid simulation, then sample it
    t_data, y_data = make_synthetic_data(
        num_points=num_data_points,
        t_start=t_start,
        t_end=t_end,
        device=device,
        sim_dt=1e-3,   # fine integration step
    )

    # post-event initial condition
    y0_raw, y0_post_event, _ = make_matlab_consistent_initial_states(device=device)
    t_ic = torch.tensor([[t_start]], device=device)
    y_ic = y0_post_event.reshape(1, -1)

    print("Raw initial Prolif:Neutrophil-lin:", float(y0_raw[IDX["Prolif:Neutrophil-lin"]]))
    print("Raw initial Quies:Neutrophil-lin:", float(y0_raw[IDX["Quies:Neutrophil-lin"]]))
    print("Post-event Prolif:Neutrophil-lin:", float(y0_post_event[IDX["Prolif:Neutrophil-lin"]]))
    print("Post-event Quies:Neutrophil-lin:", float(y0_post_event[IDX["Quies:Neutrophil-lin"]]))

    # model + scrambled parameter init
    param_module = PositiveParameterSet(
        DEFAULT_PARAMS,
        LEARNABLE_PARAMS,
        seed=0,
    ).to(device)

    out_multiple, _ = torch.max(y_data,dim=0)
    model = PINN(out_multiple=out_multiple).to(device)

    # print scrambled starting values
    print("\nScrambled learnable parameter initialization:")
    current_params = param_module.as_dict()
    for name in LEARNABLE_PARAMS:
        print(f"{name}: {float(current_params[name]):.6g}")

    # collocation points
    t_phys = torch.linspace(t_start, t_end, num_phys_points, device=device).reshape(-1, 1)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(param_module.parameters()),
        lr=1e-3,
        )

    # Exponential LR scheduler
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9999)

    epochs = int(2e4)
    train_history = []
    param_history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        loss, info = pinn_loss(
            model=model,
            param_module=param_module,
            t_phys=t_phys,
            t_data=t_data,
            y_data=y_data,
            observed_idx=None,
            t_ic=t_ic,
            y_ic=y_ic,
            lambda_phys=50.0,
            lambda_data=1.0,
            lambda_ic=10.0,
        )

        loss.backward()
        optimizer.step()

        param_history.append(list(param_module.as_dict().values()))

        # Step the scheduler AFTER optimizer.step()
        scheduler.step()

        train_history.append(info)

        if epoch % 200 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(epoch, info, f"lr={current_lr:.6e}")

    with torch.no_grad():
        yhat = model(t_data)
        aux = derived_outputs(yhat)
        print("\nFinal derived output shapes:")
        print("viability:", aux["viability"].shape)
        print("totalViableCells:", aux["totalViableCells"].shape)

    # ============================================================
    # Save trained model, learned parameters, and metadata
    # ============================================================
    save_path = "trained_pinn_model.pt"

    with torch.no_grad():
        learned_params_cpu = {
            name: float(param_module.as_dict()[name].detach().cpu())
            for name in LEARNABLE_PARAMS
        }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "param_module_state_dict": param_module.state_dict(),

        # architecture / config needed to rebuild model
        "hidden_dim": 128,
        "n_hidden": 2,
        "out_dim": len(STATE_NAMES),
        "out_multiple": out_multiple,

        # metadata needed by the plotting script
        "state_names": STATE_NAMES,
        "learnable_params": LEARNABLE_PARAMS,
        "default_params": DEFAULT_PARAMS,
        "default_y0": DEFAULT_Y0,

        # time settings
        "t_start": t_start,
        "t_end": t_end,
        "num_data_points": num_data_points,
        "num_phys_points": num_phys_points,
        
        #training data
        "t_data" : t_data.detach().cpu(),
        "y_data" : y_data.detach().cpu(),

        # optional but useful
        "train_history": train_history,
        "learned_params": learned_params_cpu,
    }

    torch.save(checkpoint, save_path)
    print(f"\nSaved trained model to: {save_path}")

    
    #param_history = param_history.detach().numpy()
    #np.savetxt("ParamHistory.csv", param_history, delimiter=",", fmt="%.6f")

    # Extract histories
    epochs_axis = range(len(train_history))
    total_loss_hist = [entry["total"] for entry in train_history]
    phys_loss_hist = [entry["loss_phys"] for entry in train_history]
    data_loss_hist = [entry["loss_data"] for entry in train_history]
    ic_loss_hist = [entry["loss_ic"] for entry in train_history]

    # Avoid log(0)
    eps = 1e-16
    total_loss_hist = [max(x, eps) for x in total_loss_hist]
    phys_loss_hist = [max(x, eps) for x in phys_loss_hist]
    data_loss_hist = [max(x, eps) for x in data_loss_hist]
    ic_loss_hist = [max(x, eps) for x in ic_loss_hist]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_axis, total_loss_hist, label="Total loss")
    plt.plot(epochs_axis, phys_loss_hist, label="Physics loss")
    plt.plot(epochs_axis, data_loss_hist, label="Data loss")
    plt.plot(epochs_axis, ic_loss_hist, label="IC loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss history")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # True parameter values
    true_params = {name: DEFAULT_PARAMS[name] for name in LEARNABLE_PARAMS}

    # Recovered parameter values
    with torch.no_grad():
        recovered_params = {
            name: float(param_module.as_dict()[name].detach().cpu())
            for name in LEARNABLE_PARAMS
        }

    # Keep same order
    param_names = LEARNABLE_PARAMS
    true_vals = np.array([true_params[name] for name in param_names], dtype=float)
    recovered_vals = np.array([recovered_params[name] for name in param_names], dtype=float)

    # Avoid log issues if any values are zero
    eps = 1e-16
    true_vals_safe = np.maximum(true_vals, eps)
    recovered_vals_safe = np.maximum(recovered_vals, eps)

    x = np.arange(len(param_names))
    width = 0.38

    plt.figure(figsize=(12, 5))
    plt.bar(x - width/2, true_vals_safe, width, label="True")
    plt.bar(x + width/2, recovered_vals_safe, width, label="Recovered")
    plt.yscale("log")
    plt.xticks(x, param_names, rotation=90)
    plt.ylabel("Parameter value")
    plt.title("True vs recovered parameters")
    plt.legend()
    plt.tight_layout()
    plt.show()
