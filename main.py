"""
FNO-2D + NeuralODE  for  2D Navier-Stokes
==========================================
Data   : user-supplied .npy files, shape [n_traj, T, 64, 64]  (e.g. vorticity)
Model  : 2D-FNO encodes spatial structure -> NeuralODE integrates in time
           du/dt = FNO2D_Dynamics(u)
           u(T)  = ODEInt(FNO2D, u0, [0..T])

Usage  :
    python fno2d_neuralode_ns.py \
        --train_data  path/to/train.npy \
        --test_data   path/to/test.npy  \
        --out_dir     results/
"""

import os, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ===========================================================================
# 1.  Data loading
# ===========================================================================
def load_data(train_path, test_path):
    """
    Expect .npy arrays with shape [n_traj, T, 64, 64].
    Returns float32 numpy arrays.
    """
    u_tr = np.load(train_path).astype(np.float32)   # [n, T, H, W]
    u_ts = np.load(test_path).astype(np.float32)    # [n, T, H, W]
    assert u_tr.ndim == 4 and u_tr.shape[-2:] == (64, 64), \
        f"Expected shape [n, T, 64, 64], got {u_tr.shape}"
    print(f"  Train {u_tr.shape}  |  Test {u_ts.shape}")
    return u_tr, u_ts


# ===========================================================================
# 2.  2-D FNO blocks
# ===========================================================================
class SpectralConv2d(nn.Module):
    """
    2-D Fourier layer: (B, C_in, H, W) -> (B, C_out, H, W)
    Keeps the lowest `modes_h x modes_w` Fourier coefficients.
    """
    def __init__(self, in_channels, out_channels, modes_h, modes_w):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes_h = modes_h
        self.modes_w = modes_w

        scale = (in_channels * out_channels) ** -0.5
        # Two quadrants of the rfft2 output (top & bottom frequencies)
        self.wr1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_h, modes_w))
        self.wi1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_h, modes_w))
        self.wr2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_h, modes_w))
        self.wi2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_h, modes_w))

    def _contract(self, x_ft, wr, wi):
        w = torch.complex(wr, wi)                         # [Ci, Co, mh, mw]
        return torch.einsum("bihw,iohw->bohw", x_ft, w)

    def forward(self, x):                                  # x: [B, Ci, H, W]
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")           # [B, Ci, H, W//2+1]

        mh, mw = self.modes_h, self.modes_w
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=x_ft.dtype, device=x.device)
        # Top-left block
        out_ft[:, :, :mh, :mw]  = self._contract(x_ft[:, :, :mh, :mw],  self.wr1, self.wi1)
        # Bottom-left block (negative frequencies in height)
        out_ft[:, :, -mh:, :mw] = self._contract(x_ft[:, :, -mh:, :mw], self.wr2, self.wi2)

        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")  # [B, Co, H, W]


class FNOBlock2d(nn.Module):
    def __init__(self, width, modes_h, modes_w):
        super().__init__()
        self.spec  = SpectralConv2d(width, width, modes_h, modes_w)
        self.local = nn.Conv2d(width, width, 1)
        self.norm  = nn.GroupNorm(min(4, width), width)

    def forward(self, x):
        return F.gelu(self.norm(self.spec(x) + self.local(x)))


class FNO2D_Dynamics(nn.Module):
    """
    Mapping  u(t) ∈ R^{H×W}  ->  du/dt ∈ R^{H×W}
    Used as the ODE right-hand side  f(t, u).
    """
    def __init__(self, H=64, W=64, width=32, modes_h=12, modes_w=12, depth=4):
        super().__init__()
        self.lift  = nn.Conv2d(1, width, 1)                     # 1 channel in (vorticity)
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width, modes_h, modes_w) for _ in range(depth)]
        )
        self.proj  = nn.Sequential(
            nn.Conv2d(width, width * 2, 1), nn.GELU(),
            nn.Conv2d(width * 2, 1, 1)                          # 1 channel out
        )

    def forward(self, t, u):        # u: [B, H, W]
        x = self.lift(u.unsqueeze(1))       # [B, W_ch, H, W]
        for blk in self.blocks:
            x = blk(x)
        return self.proj(x).squeeze(1)      # [B, H, W]


class FNO2D_NeuralODE(nn.Module):
    def __init__(self, H=64, W=64, width=32, modes_h=12, modes_w=12, depth=4):
        super().__init__()
        self.dyn = FNO2D_Dynamics(H, W, width, modes_h, modes_w, depth)

    def forward(self, u0, t_span):
        # u0: [B, H, W],  t_span: [T]  ->  [T, B, H, W]
        return odeint(self.dyn, u0, t_span, method="rk4")


# ===========================================================================
# 3.  Training
# ===========================================================================
def train_model(model, u_tr_n, dt, epochs=400, lr=2e-3,
                batch=8, window=12):
    """
    u_tr_n : normalised train array, shape [n, T, H, W]
    """
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=5e-5)

    n, T, H, W = u_tr_n.shape
    t_w = torch.arange(window + 1, dtype=torch.float32, device=DEVICE) * dt
    losses = []

    for ep in range(1, epochs + 1):
        model.train()

        # --- sample a random batch of trajectories and a random start time ---
        idx = np.random.choice(n, min(batch, n), replace=False)
        ts  = np.random.randint(0, max(1, T - window - 1))

        u0  = torch.tensor(u_tr_n[idx, ts],           device=DEVICE)   # [B, H, W]
        tgt = torch.tensor(u_tr_n[idx, ts:ts+window+1], device=DEVICE) # [B, W+1, H, W]

        pred = model(u0, t_w).permute(1, 0, 2, 3)      # [B, W+1, H, W]
        loss = F.mse_loss(pred, tgt)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())

        if ep % 50 == 0:
            print(f"  ep {ep:4d}/{epochs}  loss={loss.item():.4e}  "
                  f"lr={sched.get_last_lr()[0]:.1e}")

    return losses


# ===========================================================================
# 4.  Rollout & metrics
# ===========================================================================
@torch.no_grad()
def rollout(model, u0_np, dt, T_steps):
    """
    u0_np : [H, W]  initial condition (normalised)
    returns [T_steps+1, H, W]
    """
    model.eval()
    u0 = torch.tensor(u0_np, device=DEVICE).unsqueeze(0)       # [1, H, W]
    t  = torch.arange(T_steps + 1, dtype=torch.float32, device=DEVICE) * dt
    out = odeint(model.dyn, u0, t, method="rk4")                # [T+1, 1, H, W]
    return out.squeeze(1).cpu().numpy()                         # [T+1, H, W]


def spatial_corr_2d(a, b):
    """Per-timestep spatial Pearson correlation."""
    T = min(len(a), len(b))
    out = []
    for t in range(T):
        u = (a[t] - a[t].mean()).ravel()
        v = (b[t] - b[t].mean()).ravel()
        denom = np.linalg.norm(u) * np.linalg.norm(v) + 1e-12
        out.append(np.dot(u, v) / denom)
    return np.array(out)


# ===========================================================================
# 5.  Visualisation
# ===========================================================================
def make_figure(true_tr, true_ts, pred_tr, pred_ts,
                corr_tr, corr_ts, losses, dt, T_train, T_test,
                n_traj_label, out_path):
    """
    true_tr / pred_tr : [T_tr+1, H, W]
    true_ts / pred_ts : [T_ts+1, H, W]
    """
    BG, PNL = "#0d1117", "#161b22"
    C1, C2, C3 = "#58a6ff", "#f78166", "#3fb950"

    t_tr = np.arange(len(true_tr)) * dt
    t_ts = np.arange(len(true_ts)) * dt
    vmax = max(np.abs(true_tr).max(), np.abs(true_ts).max()) * 0.85
    rmse_ts = np.sqrt(np.mean((true_ts - pred_ts) ** 2, axis=(1, 2)))

    fig = plt.figure(figsize=(22, 16), facecolor=BG)
    gs  = gridspec.GridSpec(3, 6, hspace=0.50, wspace=0.35,
                            left=0.04, right=0.97, top=0.93, bottom=0.05)

    def ax_style(ax, title="", xl="", yl=""):
        ax.set_facecolor(PNL)
        ax.tick_params(colors="#8b949e", labelsize=7.5)
        for sp in ax.spines.values(): sp.set_color("#30363d")
        if title: ax.set_title(title, color="#c9d1d9", fontsize=9, pad=5, fontweight="bold")
        if xl:    ax.set_xlabel(xl, color="#8b949e", fontsize=8)
        if yl:    ax.set_ylabel(yl, color="#8b949e", fontsize=8)

    snap_times_tr = [0, len(true_tr) // 3, 2 * len(true_tr) // 3]
    snap_times_ts = [len(true_ts) // 3, 2 * len(true_ts) // 3, len(true_ts) - 1]

    # ── Row 0: training snapshots ────────────────────────────────────────
    for col, ti in enumerate(snap_times_tr):
        for row_off, (data, label) in enumerate([(true_tr, "GT"), (pred_tr, "Pred")]):
            ax = fig.add_subplot(gs[0, col * 2 + row_off])
            im = ax.imshow(data[ti], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           origin="lower", interpolation="bilinear")
            ax_style(ax, f"{label}  t={t_tr[ti]:.1f}")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03
                         ).ax.yaxis.set_tick_params(color="#8b949e", labelcolor="#8b949e")

    # ── Row 1: extrapolation snapshots ────────────────────────────────────
    for col, ti in enumerate(snap_times_ts):
        for row_off, (data, label) in enumerate([(true_ts, "GT"), (pred_ts, "Pred")]):
            ax = fig.add_subplot(gs[1, col * 2 + row_off])
            im = ax.imshow(data[ti], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           origin="lower", interpolation="bilinear")
            ax_style(ax, f"{label}  t={t_ts[ti]:.1f} (extrap)")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03
                         ).ax.yaxis.set_tick_params(color="#8b949e", labelcolor="#8b949e")

    # ── Row 2: metrics ────────────────────────────────────────────────────
    # Training loss
    ax = fig.add_subplot(gs[2, 0:2])
    ax.semilogy(losses, color=C1, lw=1.0, alpha=0.4)
    sm = np.convolve(losses, np.ones(20) / 20, "valid")
    ax.semilogy(np.arange(10, 10 + len(sm)), sm, color="white", lw=2.0)
    ax_style(ax, "Training Loss (MSE, smoothed)", "Epoch", "MSE")

    # Spatial correlation
    ax = fig.add_subplot(gs[2, 2:4])
    ax.plot(t_ts, corr_ts, color=C3, lw=1.5, label="Extrap rollout")
    ax.plot(t_tr, corr_tr, color=C1, lw=1.5, ls="--", label="Train rollout")
    ax.axvline(T_train, color="cyan", lw=0.9, ls=":", alpha=0.8)
    ax.axhline(0.5,     color="#555",  lw=0.7, ls="--")
    ax.set_ylim(-0.15, 1.05)
    ax_style(ax, "Spatial Correlation vs Time", "t", "Corr")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")

    # RMSE + IQR ribbon
    ax = fig.add_subplot(gs[2, 4:])
    q25 = np.percentile(np.abs(true_ts - pred_ts), 25, axis=(1, 2))
    q75 = np.percentile(np.abs(true_ts - pred_ts), 75, axis=(1, 2))
    ax.fill_between(t_ts, q25, q75, color=C2, alpha=0.3, label="IQR")
    ax.plot(t_ts, rmse_ts, color=C2, lw=1.5, label="RMSE")
    ax.axvline(T_train, color="cyan", lw=1, ls="--", alpha=0.8,
               label=f"T_train={T_train:.0f}")
    ax_style(ax, "RMSE over Extrapolation", "t", "RMSE")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")

    fig.text(0.5, 0.975,
             f"FNO-2D + NeuralODE  |  2-D Navier-Stokes  |  "
             f"{n_traj_label} traj  |  Train T={T_train}  →  Test T={T_test} "
             f"({T_test/T_train:.0f}x extrap)",
             ha="center", va="top", color="#c9d1d9",
             fontsize=11.5, fontweight="bold")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved -> {out_path}")


# ===========================================================================
# 6.  Main
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_data", type=str, required=True,
                   help="Path to train .npy  shape [n_traj, T, 64, 64]")
    p.add_argument("--test_data",  type=str, required=True,
                   help="Path to test  .npy  shape [n_traj, T, 64, 64]")
    p.add_argument("--dt",         type=float, default=0.25)
    p.add_argument("--T_train",    type=float, default=25.,
                   help="Physical time covered by train data")
    p.add_argument("--T_test",     type=float, default=75.,
                   help="Physical time covered by test data")
    # Model hyper-parameters
    p.add_argument("--width",   type=int, default=32)
    p.add_argument("--modes",   type=int, default=12,
                   help="Fourier modes kept in each spatial direction")
    p.add_argument("--depth",   type=int, default=4,
                   help="Number of FNO blocks")
    # Training hyper-parameters
    p.add_argument("--window",  type=int,   default=12)
    p.add_argument("--epochs",  type=int,   default=400)
    p.add_argument("--lr",      type=float, default=2e-3)
    p.add_argument("--batch",   type=int,   default=8)
    # Output
    p.add_argument("--out_dir", type=str, default="results")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print(" FNO-2D + NeuralODE  |  2-D Navier-Stokes")
    print("=" * 60)
    print(f" width={args.width}, modes={args.modes}, depth={args.depth}")
    print(f" window={args.window}, epochs={args.epochs}, lr={args.lr}, batch={args.batch}")

    # ---------- [1] Load data ----------
    print(f"\n[1/4] Loading data ...")
    u_tr, u_ts = load_data(args.train_data, args.test_data)
    n_traj = u_tr.shape[0]

    # Normalise with global train statistics
    mu  = float(u_tr.mean())
    sig = float(u_tr.std()) + 1e-8
    u_tr_n = (u_tr - mu) / sig
    u_ts_n = (u_ts - mu) / sig

    # ---------- [2] Build model ----------
    print("\n[2/4] Building FNO-2D + NeuralODE ...")
    model = FNO2D_NeuralODE(
        H=64, W=64,
        width=args.width,
        modes_h=args.modes,
        modes_w=args.modes,
        depth=args.depth,
    ).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_par:,}")

    # ---------- [3] Train ----------
    print(f"\n[3/4] Training {args.epochs} epochs ...")
    t0 = time.time()
    losses = train_model(
        model, u_tr_n, args.dt,
        epochs=args.epochs, lr=args.lr,
        batch=args.batch, window=args.window,
    )
    print(f"  Done in {time.time() - t0:.1f}s")

    # ---------- [4] Evaluate ----------
    print("\n[4/4] Evaluating ...")
    T_tr_s = int(args.T_train / args.dt)
    T_ts_s = int(args.T_test  / args.dt)

    pred_tr_n = rollout(model, u_tr_n[0, 0], args.dt, T_tr_s)
    pred_ts_n = rollout(model, u_ts_n[0, 0], args.dt, T_ts_s)

    # Denormalise
    pred_tr = pred_tr_n * sig + mu
    pred_ts = pred_ts_n * sig + mu
    true_tr = u_tr[0]                     # [T, H, W]
    true_ts = u_ts[0]

    corr_tr = spatial_corr_2d(true_tr, pred_tr)
    corr_ts = spatial_corr_2d(true_ts, pred_ts)

    rmse_in  = float(np.sqrt(np.mean((true_tr - pred_tr) ** 2)))
    rmse_out = float(np.sqrt(np.mean((true_ts - pred_ts) ** 2)))
    corr_mid = float(corr_ts[T_ts_s // 2])
    corr_end = float(corr_ts[-1])

    print(f"\n  Results:")
    print(f"  ├─ RMSE (train horizon)   : {rmse_in:.4f}")
    print(f"  ├─ RMSE (extrap horizon)  : {rmse_out:.4f}")
    print(f"  ├─ Spatial corr @ midpoint: {corr_mid:.4f}")
    print(f"  └─ Spatial corr @ end     : {corr_end:.4f}")

    # ---------- [5] Plot ----------
    fig_path = os.path.join(args.out_dir, "fno2d_neuralode_ns.png")
    make_figure(
        true_tr, true_ts, pred_tr, pred_ts,
        corr_tr, corr_ts, losses,
        args.dt, args.T_train, args.T_test,
        n_traj, fig_path,
    )

    # Save checkpoint
    ckpt_path = os.path.join(args.out_dir, "model.pt")
    torch.save({"model_state": model.state_dict(),
                "mu": mu, "sig": sig, "args": vars(args)}, ckpt_path)
    print(f"  Checkpoint -> {ckpt_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()