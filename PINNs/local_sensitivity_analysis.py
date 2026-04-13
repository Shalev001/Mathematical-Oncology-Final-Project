import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt


# ============================================================
# CHANGE THIS IMPORT
# Replace "pasted_code" with the name of your original model file
# ============================================================
from FinalProject2 import (
    DEFAULT_PARAMS,
    LEARNABLE_PARAMS,
    STATE_NAMES,
    IDX,
    make_matlab_consistent_initial_states,
    rk4_integrate,
    derived_outputs,
)


# ============================================================
# User settings
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

T_START = 0.01
T_END = 10.0
N_TIME = 1000

# Relative perturbation size for central differences
REL_STEP = 1e-3

# Observed states used for collinearity analysis
# Set to None to use all model states
OBSERVED_STATE_NAMES = None
# Example:
# OBSERVED_STATE_NAMES = ["Monocyte-lin", "GMP", "Prolif:Neutrophil-lin"]

# Whether to include derived outputs in the heatmap / ranking
INCLUDE_DERIVED_OUTPUTS = True

# Small number for normalization stability
EPS = 1e-10


# ============================================================
# Utilities
# ============================================================
def build_time_grid(
    t_start: float,
    t_end: float,
    n_time: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.linspace(t_start, t_end, n_time, device=device, dtype=dtype)


def make_param_tensor_dict(
    base_params: Dict[str, float],
    device: str,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    return {
        k: torch.tensor(float(v), device=device, dtype=dtype)
        for k, v in base_params.items()
    }


def simulate_system(
    param_values: Dict[str, float],
    t_eval: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Returns
    -------
    y : (N, n_states) tensor
    derived : dict[str, (N,1) tensor]
    """
    _, y0_post_event, _ = make_matlab_consistent_initial_states(device=device, dtype=dtype)
    param_tensors = make_param_tensor_dict(param_values, device=device, dtype=dtype)

    with torch.no_grad():
        y = rk4_integrate(y0_post_event, t_eval, param_tensors)
        d = derived_outputs(y)

    return y, d


def get_output_dict(
    y: torch.Tensor,
    derived: Dict[str, torch.Tensor],
    include_derived_outputs: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Returns a dict mapping output name -> (N,) tensor
    """
    out = {}
    for i, name in enumerate(STATE_NAMES):
        out[name] = y[:, i]

    if include_derived_outputs:
        for name, val in derived.items():
            out[name] = val.squeeze(1)

    return out


def central_difference_sensitivity(
    base_params: Dict[str, float],
    param_name: str,
    rel_step: float,
    t_eval: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    include_derived_outputs: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Compute d output / d param using central differences.

    Returns
    -------
    sens_dict : dict[str, (N,) tensor]
    """
    theta0 = float(base_params[param_name])

    if abs(theta0) > 0:
        h = rel_step * abs(theta0)
    else:
        h = rel_step

    params_plus = dict(base_params)
    params_minus = dict(base_params)

    params_plus[param_name] = theta0 + h
    params_minus[param_name] = theta0 - h

    y_plus, d_plus = simulate_system(params_plus, t_eval, device, dtype)
    y_minus, d_minus = simulate_system(params_minus, t_eval, device, dtype)

    out_plus = get_output_dict(y_plus, d_plus, include_derived_outputs)
    out_minus = get_output_dict(y_minus, d_minus, include_derived_outputs)

    sens = {}
    for name in out_plus:
        sens[name] = (out_plus[name] - out_minus[name]) / (2.0 * h)

    return sens


def normalized_sensitivity(
    output: torch.Tensor,
    sensitivity: torch.Tensor,
    theta_value: float,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Compute normalized sensitivity:
        S_norm(t) = (theta / (y(t)+eps)) * dy/dtheta

    Uses abs(y)+eps in denominator for stability/sign robustness.
    """
    denom = torch.abs(output) + eps
    return (theta_value / denom) * sensitivity


def aggregate_sensitivity_score(
    s_norm: torch.Tensor,
    t_eval: torch.Tensor,
) -> float:
    """
    Time-averaged absolute normalized sensitivity:
        score = (1/T) * integral |S_norm(t)| dt
    """
    t_np = t_eval.detach().cpu().numpy()
    s_np = torch.abs(s_norm).detach().cpu().numpy()
    duration = float(t_np[-1] - t_np[0])
    if duration <= 0:
        return float(np.mean(s_np))
    return float(np.trapezoid(s_np, t_np) / duration)

def build_observation_matrix(
    sens_by_param: Dict[str, Dict[str, torch.Tensor]],
    observed_output_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Build sensitivity matrix M with shape (n_observations_flat, n_params)
    where each column corresponds to one parameter, and rows stack all
    observed outputs over all time points.
    """
    param_names = list(sens_by_param.keys())
    cols = []

    for pname in param_names:
        blocks = []
        for out_name in observed_output_names:
            blocks.append(sens_by_param[pname][out_name].detach().cpu().numpy().reshape(-1))
        col = np.concatenate(blocks, axis=0)
        cols.append(col)

    M = np.column_stack(cols)
    return M, param_names


def column_correlation_matrix(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Correlation matrix between parameter-sensitivity columns.
    """
    X = M.copy()
    X = X - X.mean(axis=0, keepdims=True)

    norms = np.linalg.norm(X, axis=0, keepdims=True) + eps
    Xn = X / norms

    C = Xn.T @ Xn
    C = np.clip(C, -1.0, 1.0)
    return C


def plot_heatmap(
    data: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    figsize: Tuple[int, int] = (12, 10),
):
    plt.figure(figsize=figsize)
    plt.imshow(data, aspect="auto")
    plt.colorbar(label="Sensitivity score")
    plt.xticks(range(len(col_labels)), col_labels, rotation=90)
    plt.yticks(range(len(row_labels)), row_labels)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_ranked_bar(
    names: List[str],
    values: List[float],
    title: str,
    ylabel: str,
):
    order = np.argsort(values)[::-1]
    sorted_names = [names[i] for i in order]
    sorted_vals = [values[i] for i in order]

    plt.figure(figsize=(max(12, 0.45 * len(sorted_names)), 5))
    plt.bar(range(len(sorted_names)), sorted_vals)
    plt.xticks(range(len(sorted_names)), sorted_names, rotation=90)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_collinearity_matrix(
    C: np.ndarray,
    labels: List[str],
    title: str,
):
    plt.figure(figsize=(10, 8))
    plt.imshow(np.abs(C), vmin=0.0, vmax=1.0, aspect="auto")
    plt.colorbar(label="|column correlation|")
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.title(title)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    torch.set_default_dtype(DTYPE)

    base_params = dict(DEFAULT_PARAMS)
    t_eval = build_time_grid(T_START, T_END, N_TIME, DEVICE, DTYPE)

    # --------------------------------------------------------
    # Baseline simulation
    # --------------------------------------------------------
    y_base, d_base = simulate_system(base_params, t_eval, DEVICE, DTYPE)
    outputs_base = get_output_dict(y_base, d_base, INCLUDE_DERIVED_OUTPUTS)

    output_names = list(outputs_base.keys())

    # --------------------------------------------------------
    # Choose parameters for analysis
    # --------------------------------------------------------
    active_params = []
    for p in LEARNABLE_PARAMS:
        # Skip obviously inactive drug-effect params if they ever get included
        # This current list already excludes most of them.
        active_params.append(p)

    print("\nRunning local sensitivity analysis for parameters:")
    for p in active_params:
        print(" ", p)

    # --------------------------------------------------------
    # Compute central-difference sensitivities
    # --------------------------------------------------------
    sens_by_param: Dict[str, Dict[str, torch.Tensor]] = {}

    for i, pname in enumerate(active_params):
        print(f"[{i+1}/{len(active_params)}] Computing sensitivity for {pname} ...")
        sens = central_difference_sensitivity(
            base_params=base_params,
            param_name=pname,
            rel_step=REL_STEP,
            t_eval=t_eval,
            device=DEVICE,
            dtype=DTYPE,
            include_derived_outputs=INCLUDE_DERIVED_OUTPUTS,
        )

        # convert to normalized sensitivities
        theta0 = float(base_params[pname])
        sens_norm = {}
        for out_name in output_names:
            sens_norm[out_name] = normalized_sensitivity(
                output=outputs_base[out_name],
                sensitivity=sens[out_name],
                theta_value=theta0,
                eps=EPS,
            )

        sens_by_param[pname] = sens_norm

    # --------------------------------------------------------
    # Deliverable 1: heatmap of time-aggregated normalized sensitivity
    # rows = outputs, cols = parameters
    # --------------------------------------------------------
    heatmap = np.zeros((len(output_names), len(active_params)), dtype=float)

    for j, pname in enumerate(active_params):
        for i, out_name in enumerate(output_names):
            heatmap[i, j] = aggregate_sensitivity_score(
                sens_by_param[pname][out_name],
                t_eval,
            )

    plot_heatmap(
        data=heatmap,
        row_labels=output_names,
        col_labels=active_params,
        title="Local normalized sensitivity heatmap",
        figsize=(max(12, int(0.4 * len(active_params)) + 8), max(8, int(0.35 * len(output_names)) + 6)),
    )

    # --------------------------------------------------------
    # Deliverable 2: ranked parameter importance
    # score = average over outputs of time-aggregated abs normalized sensitivity
    # --------------------------------------------------------
    importance_scores = heatmap.mean(axis=0)

    plot_ranked_bar(
        names=active_params,
        values=importance_scores.tolist(),
        title="Ranked parameter importance",
        ylabel="Mean time-averaged |normalized sensitivity|",
    )

    print("\nRanked parameter importance:")
    order = np.argsort(importance_scores)[::-1]
    for rank, idx in enumerate(order, start=1):
        print(f"{rank:2d}. {active_params[idx]:<20} {importance_scores[idx]:.6e}")

    # --------------------------------------------------------
    # Deliverable 3: collinearity matrix for observed outputs
    # --------------------------------------------------------
    if OBSERVED_STATE_NAMES is None:
        observed_output_names = list(STATE_NAMES)
    else:
        observed_output_names = OBSERVED_STATE_NAMES

    M, param_names_for_M = build_observation_matrix(
        sens_by_param=sens_by_param,
        observed_output_names=observed_output_names,
    )

    C = column_correlation_matrix(M)

    plot_collinearity_matrix(
        C=C,
        labels=param_names_for_M,
        title="Parameter collinearity matrix from observation sensitivities",
    )

    # singular value summary
    U, svals, Vt = np.linalg.svd(M, full_matrices=False)
    cond_num = svals[0] / max(svals[-1], 1e-14)

    print("\nObservation sensitivity matrix diagnostics:")
    print("Observed outputs:", observed_output_names)
    print("Shape of M:", M.shape)
    print("Top 10 singular values:")
    for sv in svals[:10]:
        print(f"  {sv:.6e}")
    print(f"Condition number estimate: {cond_num:.6e}")

    # high collinearity pairs
    print("\nHighly collinear parameter pairs (|corr| > 0.95):")
    found = False
    for i in range(len(param_names_for_M)):
        for j in range(i + 1, len(param_names_for_M)):
            if abs(C[i, j]) > 0.95:
                found = True
                print(f"  {param_names_for_M[i]}  <->  {param_names_for_M[j]}   |corr|={abs(C[i,j]):.4f}")
    if not found:
        print("  None")

    # --------------------------------------------------------
    # Optional: show a few parameter-output sensitivity traces
    # --------------------------------------------------------
    top_k = min(4, len(active_params))
    top_params = [active_params[i] for i in order[:top_k]]

    key_outputs = ["viability", "Neutrophil-lin", "totalViableCells"]
    key_outputs = [name for name in key_outputs if name in output_names]

    if len(key_outputs) > 0:
        t_np = t_eval.detach().cpu().numpy()
        fig, axes = plt.subplots(len(key_outputs), top_k, figsize=(4 * top_k, 3.5 * len(key_outputs)), squeeze=False)

        for r, out_name in enumerate(key_outputs):
            for c, pname in enumerate(top_params):
                s_np = sens_by_param[pname][out_name].detach().cpu().numpy()
                axes[r, c].plot(t_np, s_np)
                axes[r, c].set_title(f"{out_name}\nvs {pname}")
                axes[r, c].set_xlabel("Time")
                axes[r, c].set_ylabel("Normalized sens.")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()