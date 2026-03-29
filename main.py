"""
FNO + NeuralODE Baseline for Dynamical Systems
================================================
System : Kuramoto-Sivashinsky (KS) PDE
           u_t = -u*u_x - u_xx - u_xxxx
         Fourier linear part: L(k) = k^2 - k^4
         (instability at small k, dissipation at large k => chaos)

Model  : FNO encodes spatial structure -> NeuralODE integrates in time
           du/dt = FNO_Dynamics(u)
           u(T) = ODEInt(FNO, u0, [0..T])

Setup  : small sample (20 traj), short training window (12 steps)
Eval   : temporal extrapolation to 3x training horizon
"""

import os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torchdiffeq import odeint
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

torch.manual_seed(42); np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ===========================================================================
# 1. KS pseudo-spectral ETDRK4 solver
# ===========================================================================
def make_etdrk4_coeffs(k, lin, dt, M=16):
    r  = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
    LR = dt * lin[:, None] + r[None, :]
    E  = np.exp(lin * dt)
    E2 = np.exp(lin * dt / 2)
    Q  = dt * np.real(np.mean((np.exp(LR/2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR)*(4 - 3*LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR)*(-2 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3*LR - LR**2 + np.exp(LR)*(4 - LR)) / LR**3, axis=1))
    return E, E2, Q, f1, f2, f3


def ks_integrate(u0_phys, N, L, dt, n_steps):
    """
    Integrate KS from u0_phys for n_steps.
    Returns physical-space array [n_steps+1, N].
    """
    dx = L / N
    k  = np.fft.rfftfreq(N, d=dx) * 2 * np.pi
    # KS: u_t = -u*u_x - u_xx - u_xxxx
    # Linear part in Fourier: k^2 - k^4
    lin = k**2 - k**4

    E, E2, Q, f1, f2, f3 = make_etdrk4_coeffs(k, lin, dt)

    def NL(v_hat):
        u   = np.fft.irfft(v_hat, n=N)
        u_x = np.fft.irfft(1j * k * v_hat, n=N)
        return -np.fft.rfft(u * u_x)

    u_hat = np.fft.rfft(u0_phys)
    traj  = [u0_phys.copy()]
    for _ in range(n_steps):
        Nu = NL(u_hat)
        a  = E2*u_hat + Q*Nu;  Na = NL(a)
        b  = E2*u_hat + Q*Na;  Nb = NL(b)
        c  = E2*a + Q*(2*Nb - Nu); Nc = NL(c)
        u_hat = E*u_hat + f1*Nu + 2*f2*(Na+Nb) + f3*Nc
        traj.append(np.fft.irfft(u_hat, n=N))
    return np.array(traj, dtype=np.float32)   # [n_steps+1, N]


def generate_data(N=64, L=36., dt=0.25, T_train=25., T_test=75.,
                  n_traj=20, burn=100.):
    """Generate n_traj KS trajectories; returns train & test segments."""
    x = np.linspace(0, L, N, endpoint=False)
    n_burn  = int(burn   / dt)
    n_train = int(T_train / dt)
    n_test  = int(T_test  / dt)
    trs, tss, ic_list = [], [], []

    for i in range(n_traj):
        # Smooth IC: random combination of a few Fourier modes
        np.random.seed(i + 100)
        phase = np.random.uniform(0, 2*np.pi, 4)
        amp   = np.random.uniform(0.5, 1.5, 4)
        u0 = sum(amp[j] * np.cos(2*np.pi*(j+1)*x/L + phase[j]) for j in range(4))

        # Burn-in to attractor
        u_burn = ks_integrate(u0, N, L, dt, n_burn)
        u_init = u_burn[-1]

        # Training segment
        u_tr = ks_integrate(u_init, N, L, dt, n_train)
        # Test segment (continues from training end)
        u_ts = ks_integrate(u_tr[-1], N, L, dt, n_test)

        if np.isfinite(u_tr).all() and np.isfinite(u_ts).all():
            trs.append(u_tr); tss.append(u_ts)
        if (i+1) % 5 == 0:
            print(f"  traj {len(trs)}/{n_traj}")

    return np.stack(trs), np.stack(tss), x   # [n, T+1, N], [n, T+1, N]


# ===========================================================================
# 2. FNO as the Neural ODE right-hand side
# ===========================================================================
class SpectralConv1d(nn.Module):
    def __init__(self, ic, oc, modes):
        super().__init__()
        self.modes = modes
        s = (ic * oc) ** -0.5
        self.wr = nn.Parameter(s * torch.randn(ic, oc, modes))
        self.wi = nn.Parameter(s * torch.randn(ic, oc, modes))

    def forward(self, x):                   # x: [B, C, N]
        B, C, N = x.shape
        xf  = torch.fft.rfft(x, norm="ortho")
        m   = min(self.modes, xf.shape[-1])
        w   = torch.complex(self.wr, self.wi)
        out = torch.zeros(B, w.shape[1], xf.shape[-1], dtype=xf.dtype, device=x.device)
        out[:, :, :m] = torch.einsum("bim,iom->bom", xf[:, :, :m], w[:, :, :m])
        return torch.fft.irfft(out, n=N, norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, w, modes):
        super().__init__()
        self.spec  = SpectralConv1d(w, w, modes)
        self.local = nn.Conv1d(w, w, 1)
        self.norm  = nn.GroupNorm(min(4, w), w)

    def forward(self, x):
        return F.gelu(self.norm(self.spec(x) + self.local(x)))


class FNO_Dynamics(nn.Module):
    """
    FNO that maps u(t) in R^N -> du/dt in R^N.
    Used as the ODE right-hand side f in du/dt = f(t, u).
    """
    def __init__(self, N, width=32, modes=16, depth=4):
        super().__init__()
        self.lift   = nn.Conv1d(1, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes) for _ in range(depth)])
        self.proj   = nn.Sequential(
            nn.Conv1d(width, width*2, 1), nn.GELU(),
            nn.Conv1d(width*2, 1, 1)
        )

    def forward(self, t, u):               # u: [B, N]
        x = self.lift(u.unsqueeze(1))      # [B, W, N]
        for blk in self.blocks:
            x = blk(x)
        return self.proj(x).squeeze(1)     # [B, N]


class FNO_NeuralODE(nn.Module):
    def __init__(self, N, width=32, modes=16, depth=4):
        super().__init__()
        self.dyn = FNO_Dynamics(N, width, modes, depth)

    def forward(self, u0, t_span):
        # u0: [B, N],  t_span: [T]  ->  [T, B, N]
        return odeint(self.dyn, u0, t_span, method="rk4")


# ===========================================================================
# 3. Training
# ===========================================================================
def train_model(model, u_tr_n, dt, epochs=400, lr=2e-3, batch=10, window=12):
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=5e-5)
    n, T  = u_tr_n.shape[:2]
    t_w   = torch.arange(window+1, dtype=torch.float32, device=DEVICE) * dt
    losses = []

    for ep in range(1, epochs+1):
        model.train()
        idx  = np.random.choice(n, min(batch, n), replace=False)
        ts   = np.random.randint(0, max(1, T - window - 1))
        u0   = torch.tensor(u_tr_n[idx, ts],             device=DEVICE)
        tgt  = torch.tensor(u_tr_n[idx, ts:ts+window+1], device=DEVICE)

        pred = model(u0, t_w).permute(1, 0, 2)   # [B, W+1, N]
        loss = F.mse_loss(pred, tgt)

        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        losses.append(loss.item())

        if ep % 50 == 0:
            print(f"  ep {ep:4d}/{epochs}  loss={loss.item():.4e}  "
                  f"lr={sched.get_last_lr()[0]:.1e}")
    return losses


# ===========================================================================
# 4. Rollout & metrics
# ===========================================================================
@torch.no_grad()
def rollout(model, u0_np, dt, T_steps):
    model.eval()
    u0 = torch.tensor(u0_np, device=DEVICE).unsqueeze(0)
    t  = torch.arange(T_steps+1, dtype=torch.float32, device=DEVICE) * dt
    return odeint(model.dyn, u0, t, method="rk4").squeeze(1).cpu().numpy()


def spatial_corr(a, b):
    T = min(len(a), len(b))
    out = []
    for t in range(T):
        u, v = a[t] - a[t].mean(), b[t] - b[t].mean()
        out.append(np.dot(u, v) / (np.linalg.norm(u)*np.linalg.norm(v) + 1e-12))
    return np.array(out)


# ===========================================================================
# 5. Visualisation
# ===========================================================================
def make_figure(true_tr, true_ts, pred_tr, pred_ts,
                corr_tr, corr_ts, losses, x, dt, T_train, T_test,
                n_traj_label, out):
    t_tr = np.arange(len(true_tr)) * dt
    t_ts = np.arange(len(true_ts)) * dt
    vmax = max(np.abs(true_tr).max(), np.abs(true_ts).max()) * 0.85
    BG, PNL = "#0d1117", "#161b22"
    C1, C2, C3 = "#58a6ff", "#f78166", "#3fb950"

    fig = plt.figure(figsize=(22, 15), facecolor=BG)
    gs  = gridspec.GridSpec(4, 5, hspace=0.52, wspace=0.38,
                            left=0.05, right=0.97, top=0.93, bottom=0.05)

    def ax_style(ax, title="", xl="", yl=""):
        ax.set_facecolor(PNL)
        ax.tick_params(colors="#8b949e", labelsize=7.5)
        for sp in ax.spines.values(): sp.set_color("#30363d")
        if title: ax.set_title(title, color="#c9d1d9", fontsize=9.5, pad=5, fontweight="bold")
        if xl:    ax.set_xlabel(xl, color="#8b949e", fontsize=8)
        if yl:    ax.set_ylabel(yl, color="#8b949e", fontsize=8)

    cmap = "RdBu_r"
    rmse_ts = np.sqrt(np.mean((true_ts - pred_ts)**2, axis=1))
    N = x.shape[0]

    # ── Row 0: training space-time ────────────────────────────────────────────
    for col, (data, ttl) in enumerate([
        (true_tr,                "Ground Truth (Train)"),
        (pred_tr,                "FNO+NODE Prediction (Train)"),
        (np.abs(true_tr-pred_tr),"Pointwise |Error| (Train)")]):
        ax = fig.add_subplot(gs[0, col])
        cm = cmap if col < 2 else "hot"
        ax.imshow(data.T, aspect="auto", origin="lower",
                  extent=[0, t_tr[-1], x[0], x[-1]],
                  cmap=cm, vmin=(-vmax if col < 2 else 0), vmax=vmax)
        ax_style(ax, ttl, "t", "x")
        ax.axvline(T_train, color="cyan", lw=0.8, ls="--", alpha=0.7)

    # Training loss
    ax = fig.add_subplot(gs[0, 3])
    ax.semilogy(losses, color=C1, lw=1.0, alpha=0.5)
    sm = np.convolve(losses, np.ones(20)/20, "valid")
    ax.semilogy(np.arange(10, 10+len(sm)), sm, color="white", lw=2.0)
    ax_style(ax, "Training Loss (MSE, smoothed)", "Epoch", "MSE")
    ax.set_xlim(0, len(losses))

    # Spatial correlation vs time
    ax = fig.add_subplot(gs[0, 4])
    ax.plot(t_ts, corr_ts, color=C3, lw=1.5, label="Extrap rollout")
    ax.plot(t_tr, corr_tr, color=C1, lw=1.5, ls="--", label="Train rollout")
    ax.axvline(T_train, color="cyan", lw=0.9, ls=":", alpha=0.8)
    ax.axhline(0.5, color="#555", lw=0.7, ls="--", label="corr=0.5")
    ax.set_ylim(-0.15, 1.05); ax.set_xlim(0, t_ts[-1])
    ax_style(ax, "Spatial Correlation", "t", "Corr(u_true, u_pred)")
    ax.legend(fontsize=6.5, facecolor="#21262d", labelcolor="#c9d1d9", loc="upper right")

    # ── Row 1: extrapolation space-time ──────────────────────────────────────
    for col, (data, ttl) in enumerate([
        (true_ts,                 "Ground Truth (Extrapolation 3x)"),
        (pred_ts,                 "FNO+NODE Prediction (Extrap)"),
        (np.abs(true_ts-pred_ts), "Pointwise |Error| (Extrap)")]):
        ax = fig.add_subplot(gs[1, col])
        cm = cmap if col < 2 else "hot"
        im = ax.imshow(data.T, aspect="auto", origin="lower",
                       extent=[0, t_ts[-1], x[0], x[-1]],
                       cmap=cm, vmin=(-vmax if col < 2 else 0), vmax=vmax)
        ax_style(ax, ttl, "t", "x")
        ax.axvline(T_train, color="cyan", lw=1.0, ls="--", alpha=0.9)
        if col == 2:
            plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02
                        ).ax.yaxis.set_tick_params(color="#8b949e", labelcolor="#8b949e")

    # RMSE over time
    ax = fig.add_subplot(gs[1, 3])
    ax.plot(t_ts, rmse_ts, color=C2, lw=1.5)
    ax.axvline(T_train, color="cyan", lw=0.9, ls="--", alpha=0.8,
               label=f"T_train={T_train:.0f}")
    ax.set_xlim(0, t_ts[-1])
    ax_style(ax, "RMSE over Time (Extrap)", "t", "RMSE")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")

    # Energy spectrum at mid-extrapolation
    ax = fig.add_subplot(gs[1, 4])
    mid = len(true_ts) // 2
    kk  = np.arange(1, N//2+1)
    def psd(u): return np.abs(np.fft.rfft(u))[1:]**2
    ax.loglog(kk, psd(true_ts[mid]), color=C1, lw=1.5, label="GT")
    ax.loglog(kk, psd(pred_ts[mid]), color=C2, lw=1.5, ls="--", label="Pred")
    ax_style(ax, f"Energy Spectrum t={t_ts[mid]:.1f}", "k", "E(k)")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")

    # ── Rows 2-3: snapshots ────────────────────────────────────────────────────
    n_tr_len = len(true_tr); n_ts_len = len(true_ts)
    snaps = [
        (int(n_tr_len*0.25), True,  f"t={t_tr[int(n_tr_len*0.25)]:.1f} (train)"),
        (int(n_tr_len*0.75), True,  f"t={t_tr[int(n_tr_len*0.75)]:.1f} (train)"),
        (int(n_ts_len*0.33), False, f"t={t_ts[int(n_ts_len*0.33)]:.1f} (extrap)"),
        (int(n_ts_len*0.67), False, f"t={t_ts[int(n_ts_len*0.67)]:.1f} (extrap)"),
        (int(n_ts_len*0.95), False, f"t={t_ts[int(n_ts_len*0.95)]:.1f} (extrap end)"),
    ]
    for col, (ti, is_tr, lbl) in enumerate(snaps):
        row = 2 if col < 3 else 3
        cc  = col if col < 3 else col - 3
        ax  = fig.add_subplot(gs[row, cc])
        if is_tr:
            ti = min(ti, n_tr_len-1)
            gt = true_tr[ti]; pr = pred_tr[ti]
        else:
            ti = min(ti, n_ts_len-1)
            gt = true_ts[ti]; pr = pred_ts[ti]
        ax.plot(x, gt, color=C1, lw=1.5, label="GT")
        ax.plot(x, pr, color=C2, lw=1.5, ls="--", label="Pred")
        ax_style(ax, lbl, "x", "u(x,t)")
        ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9", loc="upper right")

    # Error ribbon + RMSE
    ax = fig.add_subplot(gs[2, 3:])
    q25 = np.percentile(np.abs(true_ts - pred_ts), 25, axis=1)
    q75 = np.percentile(np.abs(true_ts - pred_ts), 75, axis=1)
    ax.fill_between(t_ts, q25, q75, color=C2, alpha=0.3, label="IQR")
    ax.plot(t_ts, rmse_ts, color=C2, lw=1.5, label="RMSE")
    ax.axvline(T_train, color="cyan", lw=1, ls="--", alpha=0.8)
    ax.set_xlim(0, t_ts[-1])
    ax_style(ax, "Error Statistics over Extrapolation", "t", "|error|")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")

    # Error histogram at end
    ax = fig.add_subplot(gs[3, 3:])
    ax.hist((true_ts[-1] - pred_ts[-1]).flatten(), bins=40,
            color=C2, alpha=0.75, edgecolor="none")
    ax.axvline(0, color="white", lw=0.8)
    ax_style(ax, f"Error Distribution at t={t_ts[-1]:.1f} (extrap end)", "Error", "Count")

    # Main title
    fig.text(0.5, 0.975,
             f"FNO + NeuralODE  |  Kuramoto-Sivashinsky Equation  |"
             f"  {n_traj_label} traj (small sample)  |  Train T={T_train}  ->  Test T={T_test} (3x extrap)",
             ha="center", va="top", color="#c9d1d9", fontsize=11.5, fontweight="bold")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved -> {out}")


# ===========================================================================
# 6. Main
# ===========================================================================
if __name__ == "__main__":
    # -- Config --
    N       = 64      # spatial grid points
    L       = 36.     # domain length (ensures KS chaos)
    dt      = 0.25    # time step
    T_TRAIN = 25.     # training horizon
    T_TEST  = 75.     # test horizon (3x)
    N_TRAJ  = 20      # small sample
    BURN    = 100.    # burn-in to attractor

    WIDTH   = 24      # FNO channel width
    MODES   = 16      # Fourier modes kept
    DEPTH   = 3       # FNO blocks
    WINDOW  = 8      # training rollout steps
    EPOCHS  = 200
    LR      = 2e-3
    BATCH   = 8

    print("=" * 60)
    print(" FNO + NeuralODE  |  KS Equation  |  Small-Sample Baseline")
    print("=" * 60)
    print(f" N={N}, L={L}, dt={dt}, T_train={T_TRAIN}, T_test={T_TEST}")
    print(f" N_traj={N_TRAJ}, width={WIDTH}, modes={MODES}, depth={DEPTH}")
    print(f" window={WINDOW}, epochs={EPOCHS}, lr={LR}, batch={BATCH}")

    # [1] Data generation
    print(f"\n[1/4] Generating {N_TRAJ} KS trajectories ...")
    u_tr, u_ts, x = generate_data(N, L, dt, T_TRAIN, T_TEST, N_TRAJ, BURN)
    print(f"  Train {u_tr.shape}  Test {u_ts.shape}")

    mu  = float(u_tr.mean())
    sig = float(u_tr.std()) + 1e-8
    u_tr_n = (u_tr - mu) / sig
    u_ts_n = (u_ts - mu) / sig

    # [2] Model
    print("\n[2/4] Building FNO + NeuralODE ...")
    model = FNO_NeuralODE(N, WIDTH, MODES, DEPTH).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_par:,}")

    # [3] Training
    print(f"\n[3/4] Training {EPOCHS} epochs (window={WINDOW} steps) ...")
    t0 = time.time()
    losses = train_model(model, u_tr_n, dt, EPOCHS, LR, BATCH, WINDOW)
    print(f"  Training complete in {time.time()-t0:.1f}s")

    # [4] Evaluation
    print("\n[4/4] Evaluating temporal extrapolation ...")
    T_tr_s = int(T_TRAIN / dt)
    T_ts_s = int(T_TEST  / dt)

    # Roll out model from initial conditions
    pred_tr_n = rollout(model, u_tr_n[0, 0], dt, T_tr_s)   # train horizon
    pred_ts_n = rollout(model, u_ts_n[0, 0], dt, T_ts_s)   # test horizon

    # Denormalise
    pred_tr = pred_tr_n * sig + mu
    pred_ts = pred_ts_n * sig + mu
    true_tr = u_tr[0]
    true_ts = u_ts[0]

    corr_tr = spatial_corr(true_tr, pred_tr)
    corr_ts = spatial_corr(true_ts, pred_ts)

    rmse_in  = float(np.sqrt(np.mean((true_tr - pred_tr)**2)))
    rmse_out = float(np.sqrt(np.mean((true_ts - pred_ts)**2)))
    corr_mid = float(corr_ts[T_ts_s // 2])
    corr_end = float(corr_ts[-1])

    print(f"\n  Results:")
    print(f"  ├─ RMSE (train horizon)   : {rmse_in:.4f}")
    print(f"  ├─ RMSE (extrap horizon)  : {rmse_out:.4f}")
    print(f"  ├─ Spatial corr @ 1.5x T  : {corr_mid:.4f}")
    print(f"  └─ Spatial corr @ 3x T    : {corr_end:.4f}")

    make_figure(true_tr, true_ts, pred_tr, pred_ts,
                corr_tr, corr_ts, losses, x, dt, T_TRAIN, T_TEST, N_TRAJ,
                "/mnt/user-data/outputs/fno_neuralode_results.png")
    print("\nDone.")