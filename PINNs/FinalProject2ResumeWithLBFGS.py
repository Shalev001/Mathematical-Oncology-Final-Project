import torch
import matplotlib.pyplot as plt
from FinalProject2 import (
    PINN,
    PositiveParameterSet,
    pinn_loss,
    make_matlab_consistent_initial_states,
    DEFAULT_PARAMS,
    LEARNABLE_PARAMS,
    STATE_NAMES,
)

# Assumes these are imported from your original script:
# from your_original_script import (
#     PINN,
#     PositiveParameterSet,
#     pinn_loss,
#     make_matlab_consistent_initial_states,
#     STATE_NAMES,
#     DEFAULT_PARAMS,
#     LEARNABLE_PARAMS,
# )

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
checkpoint_path = "trained_pinn_model_lbfgs_resumed.pt"
#checkpoint_path = "trained_pinn_model.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

lbfgs_steps = 20
num_phys_points = None   # use checkpoint value if None

lambda_phys = 1.0
lambda_data = 1.0
lambda_ic = 10.0

lbfgs_lr = 1.0
lbfgs_max_iter = 200
lbfgs_history_size = 100
lbfgs_tolerance_grad = 1e-12
lbfgs_tolerance_change = 1e-12

# ------------------------------------------------------------
# Load checkpoint
# ------------------------------------------------------------
ckpt = torch.load(checkpoint_path, map_location=device)

hidden_dim = ckpt["hidden_dim"]
n_hidden = ckpt["n_hidden"]
out_dim = ckpt["out_dim"]
out_multiple = ckpt["out_multiple"].to(device)

t_start = ckpt["t_start"]
t_end = ckpt["t_end"]

if num_phys_points is None:
    num_phys_points = ckpt["num_phys_points"]

t_data = ckpt["t_data"].to(device)
y_data = ckpt["y_data"].to(device)

print(t_data.shape)

# ------------------------------------------------------------
# Rebuild model and parameter module
# ------------------------------------------------------------
param_module = PositiveParameterSet(
    DEFAULT_PARAMS,
    LEARNABLE_PARAMS,
    seed=None,  # seed does not matter because we immediately load the state
).to(device)

model = PINN(
    hidden_dim=hidden_dim,
    n_hidden=n_hidden,
    out_dim=out_dim,
    out_multiple=out_multiple,
).to(device)

model.load_state_dict(ckpt["model_state_dict"])
param_module.load_state_dict(ckpt["param_module_state_dict"])

# ------------------------------------------------------------
# Rebuild IC and collocation points
# ------------------------------------------------------------
y0_raw, y0_post_event, _ = make_matlab_consistent_initial_states(device=device)
t_ic = torch.tensor([[t_start]], dtype=t_data.dtype, device=device)
y_ic = y0_post_event.reshape(1, -1)

t_phys = torch.linspace(
    t_start, t_end, num_phys_points, dtype=t_data.dtype, device=device
).reshape(-1, 1)

# ------------------------------------------------------------
# Recover previous history if present
# ------------------------------------------------------------
train_history = ckpt.get("train_history", []).copy()

# ------------------------------------------------------------
# LBFGS optimizer
# ------------------------------------------------------------
optimizer = torch.optim.LBFGS(
   list(model.parameters()) + list(param_module.parameters()),
   lr=lbfgs_lr,
   max_iter=lbfgs_max_iter,
   history_size=lbfgs_history_size,
   tolerance_grad=lbfgs_tolerance_grad,
   tolerance_change=lbfgs_tolerance_change,
   line_search_fn="strong_wolfe",
)
# optimizer = torch.optim.LBFGS(
#     list(param_module.parameters()),
#     lr=lbfgs_lr,
#     max_iter=lbfgs_max_iter,
#     history_size=lbfgs_history_size,
#     tolerance_grad=lbfgs_tolerance_grad,
#     tolerance_change=lbfgs_tolerance_change,
#     line_search_fn="strong_wolfe",
# )

# ------------------------------------------------------------
# Resume training
# ------------------------------------------------------------
latest_info = {}

for step in range(lbfgs_steps):
    def closure():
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
            lambda_phys=lambda_phys,
            lambda_data=lambda_data,
            lambda_ic=lambda_ic,
        )

        loss.backward()

        latest_info.clear()
        latest_info.update(info)
        return loss

    loss = optimizer.step(closure)
    train_history.append(dict(latest_info))

    if step % 1 == 0:
        print(f"LBFGS step {step}: {latest_info}")

# ------------------------------------------------------------
# Save resumed checkpoint
# ------------------------------------------------------------
with torch.no_grad():
    learned_params_cpu = {
        name: float(param_module.as_dict()[name].detach().cpu())
        for name in LEARNABLE_PARAMS
    }

resumed_checkpoint = {
    "model_state_dict": model.state_dict(),
    "param_module_state_dict": param_module.state_dict(),

    "hidden_dim": hidden_dim,
    "n_hidden": n_hidden,
    "out_dim": out_dim,
    "out_multiple": out_multiple.detach().cpu(),

    "state_names": ckpt.get("state_names", STATE_NAMES),
    "learnable_params": ckpt.get("learnable_params", LEARNABLE_PARAMS),
    "default_params": ckpt.get("default_params", DEFAULT_PARAMS),
    "default_y0": ckpt.get("default_y0", None),

    "t_start": t_start,
    "t_end": t_end,
    "num_data_points": ckpt.get("num_data_points", t_data.shape[0]),
    "num_phys_points": num_phys_points,

    "t_data": t_data.detach().cpu(),
    "y_data": y_data.detach().cpu(),

    "train_history": train_history,
    "learned_params": learned_params_cpu,
}

resume_save_path = "trained_pinn_model_lbfgs_resumed.pt"
torch.save(resumed_checkpoint, resume_save_path)
print(f"\nSaved resumed model to: {resume_save_path}")

# ------------------------------------------------------------
# Plot full loss history
# ------------------------------------------------------------
epochs_axis = range(len(train_history))
total_loss_hist = [max(entry["total"], 1e-16) for entry in train_history]
phys_loss_hist = [max(entry["loss_phys"], 1e-16) for entry in train_history]
data_loss_hist = [max(entry["loss_data"], 1e-16) for entry in train_history]
ic_loss_hist = [max(entry["loss_ic"], 1e-16) for entry in train_history]

plt.figure(figsize=(8, 5))
plt.plot(epochs_axis, total_loss_hist, label="Total loss")
plt.plot(epochs_axis, phys_loss_hist, label="Physics loss")
plt.plot(epochs_axis, data_loss_hist, label="Data loss")
plt.plot(epochs_axis, ic_loss_hist, label="IC loss")
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training loss history after LBFGS resume")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()