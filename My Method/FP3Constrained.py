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

BRANCH_GROUP = [
    "kbranch_MK",
    "kbranch_GMP",
    "kbranch_Erythroid",
    "kbranch_Lymphoid_leftover",
]


def inverse_softplus(x: float) -> torch.Tensor:
    x = float(x)
    return torch.log(torch.expm1(torch.tensor(x, dtype=torch.float32)))


def inverse_sigmoid_clamped(x: float, eps: float = 1e-6) -> torch.Tensor:
    x = float(x)
    x = min(max(x, eps), 1.0 - eps)
    xt = torch.tensor(x, dtype=torch.float32)
    return torch.log(xt / (1.0 - xt))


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
        branch_learned = any(name in self.learnable_names for name in branch_names)

        if branch_learned:
            raw_logits = branch_raw_scale * torch.randn(4, dtype=torch.float32)
            self.register_parameter("BRANCH_GROUP__raw", nn.Parameter(raw_logits))

        for name, value in param_dict.items():
            if name in branch_names and branch_learned:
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
        if hasattr(self, "BRANCH_GROUP__raw"):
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
            elif kind == "unit_interval":
                return torch.sigmoid(raw)
            else:
                raise ValueError(f"Unknown parameter kind for {name}: {kind}")

        return getattr(self, self.name_to_buffer[name])

    def as_dict(self) -> Dict[str, torch.Tensor]:
        out = {}

        for name in self.name_to_buffer:
            out[name] = getattr(self, self.name_to_buffer[name])

        for name in self.learnable_names:
            out[name] = self.get(name)

        if hasattr(self, "BRANCH_GROUP__raw"):
            out["kbranch_MK"] = self.get("kbranch_MK")
            out["kbranch_GMP"] = self.get("kbranch_GMP")
            out["kbranch_Erythroid"] = self.get("kbranch_Erythroid")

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

    info = {"mse": float(loss.detach().cpu())}
    return loss, info, y_pred


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    torch.manual_seed(42)
    np.random.seed(42)

    t_start = 0.01
    t_end = 10.0
    num_time_points = 200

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

    with torch.no_grad():
        y_true = simulate_true_solution(
            t_eval=t_eval,
            y0=y0_post_event,
            device=device,
            dtype=dtype,
        )

    state_scales = torch.max(torch.abs(y_true), dim=0).values
    state_scales = torch.clamp(state_scales, min=1.0)

    param_module = ConstrainedParameterSet(
        DEFAULT_PARAMS,
        LEARNABLE_PARAMS,
        seed=0,
    ).to(device)

    optimizer = torch.optim.Adam(param_module.parameters(), lr=4e-2)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9995)

    epochs = 500
    train_history = []
    param_history = []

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

        with torch.no_grad():
            current_dict = param_module.as_dict()
            param_history.append([
                float(current_dict[name].detach().cpu())
                for name in LEARNABLE_PARAMS
            ])

        train_history.append(info)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:5d} | mse = {info['mse']:.6e}")

    with torch.no_grad():
        recovered_params = {
            name: float(param_module.as_dict()[name].detach().cpu())
            for name in LEARNABLE_PARAMS
        }

    print("\nRecovered parameters:")
    for name in LEARNABLE_PARAMS:
        print(f"{name}: {recovered_params[name]:.6g}")

    torch.save(param_module.state_dict(), "param_module_constrained.pt")