import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# -------------------------------
# Problem setup: dC/dt = -k C
# -------------------------------

torch.manual_seed(42)
np.random.seed(42)


class DrugPINN(nn.Module):
    def __init__(self, hidden_layers=(32, 32, 32)):
        super().__init__()
        layers = []
        in_features = 1
        for h in hidden_layers:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.Tanh())
            in_features = h
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, t):
        return self.net(t)


def true_solution(t, C0, k):
    return C0 * np.exp(-k * t)


def train_drug_pinn(
    # Number of optimization steps
    epochs=4000,
    # Number of collocation points per epoch
    M=128,
    # C0: initial plasma concentration in mg/L (10 mg/L is a typical
    # therapeutic level for several small‑molecule drugs)
    C0=10.0,
    # k: elimination rate constant in 1/hour. 0.1 1/h corresponds to a
    # half‑life t_half ≈ ln(2)/k ≈ 6.9 hours, which is common for many
    # medications.
    k=0.1,
    lam_bc=10.0,
    # Time horizon in hours
    t_max=24.0,
    lr=1e-3,
):
    device = torch.device("cpu") # use GPU if you have one :-)
    model = DrugPINN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    # Fixed BC point at t = 0
    t_bc = torch.zeros((1, 1), dtype=torch.float32, device=device)
    C0_tensor = torch.full((1, 1), float(C0), dtype=torch.float32, device=device)

    # Normalize time for the network input: t_norm in [0, 1]
    # We must adjust the derivative: dC/dt = (dC/dt_norm) * (dt_norm/dt)
    # dt_norm/dt = 1/t_max
    
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Sample t in domain [0, t_max]
        t_colloc = torch.rand((M, 1), dtype=torch.float32, device=device) * t_max
        t_colloc.requires_grad_(True)
        
        # Normalize input for the model
        t_norm = t_colloc / t_max
        C_pred = model(t_norm)

        # Compute gradient w.r.t. t_colloc (using chain rule implicitly via autograd if we used t_colloc in graph)
        # However, it's cleaner to compute grad w.r.t t_norm and scale manually
        dC_dt_norm = torch.autograd.grad(
            C_pred,
            t_norm,
            grad_outputs=torch.ones_like(C_pred),
            create_graph=True,
        )[0]
        
        dCdt = dC_dt_norm * (1.0 / t_max)

        # Physics residual: dC/dt + k C = 0
        physics_res = dCdt + k * C_pred
        physics_loss = torch.mean(physics_res**2)

        # Boundary condition: t=0 -> t_norm=0
        t_bc_norm = torch.zeros((1, 1), dtype=torch.float32, device=device)
        C_bc = model(t_bc_norm)
        bc_loss = 0.5 * torch.mean((C_bc - C0_tensor) ** 2)

        total_loss = physics_loss + lam_bc * bc_loss
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1:5d}/{epochs} | "
                f"Total: {total_loss.item():.3e} | "
                f"Physics: {physics_loss.item():.3e} | "
                f"BC: {bc_loss.item():.3e}"
            )

    return model, np.array(loss_history), dict(
        C0=C0, k=k, lam_bc=lam_bc, M=M, t_max=t_max
    )


def plot_loss(loss_history, filename="drug_pinn_loss.png"):
    plt.rcParams.update({"font.size": 18})

    fig, ax = plt.subplots(figsize=(8, 5))
    # Rescale epoch axis to run from 0 to 100 for clearer visualization
    epochs_scaled = np.linspace(0.0, 100.0, len(loss_history))
    
    # Use semilogy to see details of the loss decrease
    ax.semilogy(epochs_scaled, loss_history, color="black", linewidth=2)
    
    ax.set_xlabel("Epoch (0–100)")
    ax.set_ylabel("Loss (Log Scale)")
    ax.set_title("Training Loss")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def create_animation(
    model,
    config,
    filename="drug_pinn_concentration.gif",
    duration_seconds=5.0,
    fps=25,
):
    C0 = config["C0"]
    k = config["k"]
    t_max = config["t_max"]

    device = torch.device("cpu")
    model.eval()

    # Time grid for evaluation
    t_np = np.linspace(0.0, t_max, 200)
    # Normalize time for inference!
    t_norm = torch.tensor(t_np.reshape(-1, 1) / t_max, dtype=torch.float32, device=device)

    with torch.no_grad():
        C_pred_np = model(t_norm).cpu().numpy().flatten()

    C_true_np = true_solution(t_np, C0, k)

    # Ground truth scatter points (static)
    t_gt = np.linspace(0.0, t_max, 25)
    C_gt = true_solution(t_gt, C0, k)

    plt.rcParams.update({"font.size": 18})
    fig, ax = plt.subplots(figsize=(8, 5))

    # Static ground-truth scatter
    scatter_gt = ax.scatter(t_gt, C_gt, color="blue", label="Ground truth", s=40)

    # Line for NN prediction, updated over time
    (line_pred,) = ax.plot([], [], color="red", linewidth=2, label="PINN prediction")

    # Moving marker on predicted curve
    (marker_pred,) = ax.plot([], [], "ro", markersize=8)

    ax.set_xlim(0.0, t_max)
    ax.set_ylim(0.0, 1.1 * C0)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Concentration (mg/L)")
    ax.set_title("Drug Concentration Decay")
    ax.legend()
    ax.grid(False)

    # Adjust layout to prevent label cutoff
    fig.tight_layout()

    total_frames = int(duration_seconds * fps)

    def init():
        line_pred.set_data([], [])
        marker_pred.set_data([], [])
        return line_pred, marker_pred, scatter_gt

    def update(frame):
        # Fraction of time covered
        frac = frame / (total_frames - 1)
        idx = max(1, int(frac * (len(t_np) - 1)))

        t_seg = t_np[:idx]
        C_seg = C_pred_np[:idx]

        line_pred.set_data(t_seg, C_seg)

        # Matplotlib expects sequences, not scalars
        marker_pred.set_data([t_np[idx - 1]], [C_pred_np[idx - 1]])

        return line_pred, marker_pred, scatter_gt

    anim = FuncAnimation(
        fig,
        update,
        frames=total_frames,
        init_func=init,
        blit=True,
        interval=1000.0 / fps,
    )

    writer = PillowWriter(fps=fps)
    anim.save(filename, writer=writer)
    plt.close(fig)


def main():
    model, loss_history, config = train_drug_pinn()
    plot_loss(loss_history)
    create_animation(model, config)
    print("Training loss plot saved as 'drug_pinn_loss.png'.")
    print("Concentration animation saved as 'drug_pinn_concentration.gif'.")


if __name__ == "__main__":
    main()