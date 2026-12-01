"""
Conditional physics-based diffusion model for joint precipitation-streamflow event synthesis.
Setup: 20-day (480 h) events, peak anchored at hour 168, channels = [P, Q].

"""
import argparse
import copy
import math
import json
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L_EVENT, PEAK_IDX = 480, 168
ANTE_H = 48                      # antecedent flow = mean Q over the first 48 h of the event (far before the rise)
COND_DIM = 5



# --------------------------------------------------------------------------- #
# Preprocessing and conditioning
# --------------------------------------------------------------------------- #
CONT = [0, 3, 4]                 # continuous conditioning dims (standardised); dims 1, 2 are sin/cos of the season


class Scaler:
    """log1p + per-channel standardisation; builds the 5-d conditioning vector
    [z(log Q_peak), sin(season), cos(season), z(log1p total P), z(log1c_newp antecedent Q)]."""

    def __init__(self, p_scale=1.0):
        self.ps = p_scale              # P is transformed as log1p(P / p_scale) (mm/h); smaller = more resolution near 0

    def _z(self, P, Q):
        return np.stack([np.log1p(P / self.ps), np.log1p(Q)], 1)

    def fit(self, P, Q, doy):
        z = self._z(P, Q)                                         # (N, 2, L)
        self.mu = z.mean((0, 2), keepdims=True)
        self.sd = z.std((0, 2), keepdims=True) + 1e-6
        c = self._raw_cond(P, Q, doy)
        self.cmu, self.csd = c[:, CONT].mean(0), c[:, CONT].std(0) + 1e-6
        return self

    @staticmethod
    def _raw_cond(P, Q, doy):
        ang = 2 * np.pi * np.asarray(doy) / 365.25
        return np.stack([np.log(Q.max(1)), np.sin(ang), np.cos(ang), np.log1p(P.sum(1)),
                         np.log1p(Q[:, :ANTE_H].mean(1))], 1)

    def cond(self, P, Q, doy):
        c = self._raw_cond(P, Q, doy)
        c[:, CONT] = (c[:, CONT] - self.cmu) / self.csd
        return c.astype(np.float32)

    def encode(self, P, Q):                                      # numpy -> normalised (N, 2, L)
        return ((self._z(P, Q) - self.mu) / self.sd).astype(np.float32)

    def decode(self, x):                                         # torch, differentiable
        mu = torch.as_tensor(self.mu, device=x.device, dtype=x.dtype)
        sd = torch.as_tensor(self.sd, device=x.device, dtype=x.dtype)
        z = torch.expm1(x * sd + mu)
        return (self.ps * z[:, 0]).clamp(min=0), z[:, 1].clamp(min=0)   # P mm/h, Q m3/s


# --------------------------------------------------------------------------- #
# Water-balance constraint:  dS = sum(P) - sum(ET) - sum(Q_mm)
# --------------------------------------------------------------------------- #
class WaterBalance:
    def __init__(self, area_km2):
        self.k = 3.6 / area_km2        # m3/s (hourly) -> mm of basin-average depth per hour

    def fit_bounds(self, P, Q, ET_sum, margin=0.10):
        """Allowed storage change = observed range over TRAIN events, widened by `margin`."""
        ds = P.sum(1) - ET_sum - self.k * Q.sum(1)
        pad = margin * (ds.max() - ds.min())
        self.lo, self.hi = float(ds.min() - pad), float(ds.max() + pad)
        self.scale = self.hi - self.lo
        return self

    def residual(self, P, Q, ET_sum):
        return P.sum(1) - ET_sum - self.k * Q.sum(1)

    def penalty(self, P, Q, ET_sum):                             
        ds = self.residual(P, Q, ET_sum)
        viol = F.relu(ds - self.hi) + F.relu(self.lo - ds)
        return (viol / self.scale) ** 2

    @torch.no_grad()
    def project(self, P, Q, ET_sum, s_max=1.3):
        """Rescale Q toward the bounds, with clipped scaling to protect hydrograph shape."""
        eps = 0.01 * self.scale                                  
        tgt = self.residual(P, Q, ET_sum).clamp(self.lo + eps, self.hi - eps)
        q_req = (P.sum(1) - ET_sum - tgt) / self.k
        s = (q_req / (Q.sum(1) + 1e-6)).clamp(1 / s_max, s_max)
        return Q * s[:, None]

    def excess(self, P, Q, ET_sum):                              
        ds = self.residual(P, Q, ET_sum)
        return F.relu(ds - self.hi) + F.relu(self.lo - ds)

    def violation_rate(self, P, Q, ET_sum):
        ds = self.residual(P, Q, ET_sum)
        return ((ds < self.lo) | (ds > self.hi)).float().mean().item()


# --------------------------------------------------------------------------- #
# 1-D U-Net denoiser
# --------------------------------------------------------------------------- #
def t_embed(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, ci, co, ed, p=0.1):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ci), nn.Conv1d(ci, co, 5, padding=2)
        self.n2, self.c2 = nn.GroupNorm(8, co), nn.Conv1d(co, co, 5, padding=2)
        self.e = nn.Linear(ed, co)
        self.sk = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()
        self.dp = nn.Dropout(p)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None]
        h = self.c2(self.dp(F.silu(self.n2(h))))
        return h + self.sk(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.a = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        h = self.n(x).transpose(1, 2)
        h, _ = self.a(h, h, h)
        return x + h.transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, in_ch=2, cond_dim=COND_DIM, base=64, mult=(1, 2, 4, 4), ed=128, p_drop=0.1):
        super().__init__()
        chs = [base * m for m in mult]
        self.ed, n = ed, len(chs)
        self.t_mlp = nn.Sequential(nn.Linear(ed, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.null = nn.Parameter(torch.zeros(cond_dim))          
        self.inp = nn.Conv1d(in_ch, chs[0], 5, padding=2)

        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        for i, co in enumerate(chs):
            self.enc.append(nn.ModuleList([Res(c, co, ed, p_drop), Res(co, co, ed, p_drop)]))
            self.down.append(nn.Conv1d(co, co, 4, 2, 1) if i < n - 1 else nn.Identity())
            c = co
        self.mid1, self.attn, self.mid2 = Res(c, c, ed, p_drop), Attn(c), Res(c, c, ed, p_drop)

        self.dec, self.up = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(n)):
            self.dec.append(nn.ModuleList([Res(2 * chs[i], chs[i], ed, p_drop), Res(chs[i], chs[i], ed, p_drop)]))
            self.up.append(nn.ConvTranspose1d(chs[i], chs[i - 1], 4, 2, 1) if i > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv1d(chs[0], in_ch, 5, padding=2))

    def forward(self, x, t, cond, drop=None):
        if drop is not None:                                     
            cond = torch.where(drop[:, None], self.null.expand_as(cond), cond)
        e = self.t_mlp(t_embed(t, self.ed)) + self.c_mlp(cond)
        h, skips = self.inp(x), []
        for (r1, r2), d in zip(self.enc, self.down):
            h = r2(r1(h, e), e)
            skips.append(h)
            h = d(h)
        h = self.mid2(self.attn(self.mid1(h, e)), e)
        for (r1, r2), u in zip(self.dec, self.up):
            h = r2(r1(torch.cat([h, skips.pop()], 1), e), e)
            h = u(h)
        return self.out(h)


# --------------------------------------------------------------------------- #
# Diffusion: cosine schedule, training, DDIM sampling with constraint guidance
# --------------------------------------------------------------------------- #
class Diffusion:
    def __init__(self, T=1000, device="cpu"):
        s, steps = 0.008, torch.arange(T + 1, dtype=torch.float64) / T
        ab = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.T = T
        self.ab = torch.cumprod(1 - betas, 0).float().to(device)


def train(model, x, c, steps=20000, bs=16, lr=2e-4, p_uncond=0.1, ema_decay=0.999, device="cpu", log=500,
          snap_steps=(), on_snap=None, x_val=None, c_val=None, weight_decay=1e-2, cond_noise=0.0):
    model.to(device).train()
    diff, ema = Diffusion(device=device), copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    x, c = torch.as_tensor(x, device=device), torch.as_tensor(c, device=device)
    best, hist, run = None, [], []
    if x_val is not None and len(x_val):
        x_val, c_val = torch.as_tensor(x_val, device=device), torch.as_tensor(c_val, device=device)
        g = torch.Generator().manual_seed(123)                       
        R = 16                                                      
        v_t = (((torch.arange(R)[:, None] + torch.rand(R, len(x_val), generator=g)) * diff.T / R).long()
               .clamp(max=diff.T - 1).to(device))
        v_eps = torch.randn((R,) + tuple(x_val.shape), generator=g).to(device)

        @torch.no_grad()
        def val_loss(m):
            tot = 0.0
            for r in range(R):
                ab_ = diff.ab[v_t[r]][:, None, None]
                xt_ = ab_.sqrt() * x_val + (1 - ab_).sqrt() * v_eps[r]
                tot += F.mse_loss(m(xt_, v_t[r], c_val), v_eps[r]).item()
            return tot / R
    for it in range(1, steps + 1):
        idx = torch.randint(0, len(x), (bs,), device=device)
        x0, cond = x[idx], c[idx]
        t = torch.randint(0, diff.T, (bs,), device=device)
        eps = torch.randn_like(x0)
        ab = diff.ab[t][:, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        if cond_noise > 0:                                           
            cond = cond + cond_noise * torch.randn_like(cond)
        loss = F.mse_loss(model(xt, t, cond, torch.rand(bs, device=device) < p_uncond), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d_ema = min(ema_decay, (1 + it) / (10 + it))             
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d_ema)
        run.append(loss.item())
        if it % log == 0:
            msg = f"step {it:6d}  loss {loss.item():.4f}"
            vl = float("nan")
            if x_val is not None and len(x_val):
                vl = val_loss(ema)
                msg += f"  val {vl:.4f}"
                if best is None or vl < best[0]:
                    best = (vl, it, copy.deepcopy(ema.state_dict()))
            print(msg)
            hist.append((it, float(np.mean(run)), vl))
            run = []
        if on_snap is not None and it in snap_steps and it < steps:
            on_snap(copy.deepcopy(ema), it)                          # evaluate intermediate checkpoints
    ema.history = hist                                               # (step, mean train loss, val loss) for plotting
    ema.best = best                                                  # (val loss, step, weights) at the lowest validation loss
    return ema



def sample(model, diff, scaler, wb, cond, ET_sum, n_steps=50, cfg=1.5, lam=5.0, guide_from=0.5, x_range=None, device="cpu"):
    B = cond.shape[0]
    cond, ET_sum = cond.to(device), ET_sum.to(device)
    lo, hi = (-5.0, 5.0) if x_range is None else (x_range[0].to(device), x_range[1].to(device))   # per-channel clamp
    x = torch.randn(B, 2, L_EVENT, device=device)
    ts = torch.linspace(diff.T - 1, 0, n_steps).round().long()
    all_drop = torch.ones(B, dtype=torch.bool, device=device)
    for i, t in enumerate(ts.tolist()):
        tt = torch.full((B,), t, device=device)
        ab = diff.ab[t]
        ab_prev = diff.ab[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=device)
        guide = wb is not None and t < guide_from * diff.T
        with torch.set_grad_enabled(guide):
            xin = x.detach().requires_grad_(guide)
            e_c, e_u = model(xin, tt, cond), model(xin, tt, cond, all_drop)
            eps = e_u + cfg * (e_c - e_u)
            if guide:
                x0 = ((xin - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(lo, hi)
                P, Q = scaler.decode(x0)
                g = torch.autograd.grad(wb.penalty(P, Q, ET_sum).sum(), xin)[0]
                eps = eps + (1 - ab).sqrt() * lam * g
        eps = eps.detach()
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(lo, hi)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x


@torch.no_grad()
def generate(model, diff, scaler, wb, cond, ET_sum, p_min=0.02, s_max=1.3, device="cpu", **kw):
    x = sample(model, diff, scaler, wb, cond, ET_sum, device=device, **kw)
    P, Q = scaler.decode(x)
    P = torch.where(P < p_min, torch.zeros_like(P), P)
    return P, wb.project(P, Q, ET_sum.to(device), s_max)


def make_conditions(c_train, n, rng, jitter=0.3, tail_bias=0.0, season_jitter_days=10.0, correlated=True):
    w = np.exp(tail_bias * c_train[:, 0])
    parent = rng.choice(len(c_train), n, p=w / w.sum())
    c = c_train[parent].copy()
    if correlated:                                  
        cov = np.cov(c_train[:, CONT].T) + 1e-6 * np.eye(len(CONT))
        c[:, CONT] += jitter * rng.standard_normal((n, len(CONT))) @ np.linalg.cholesky(cov).T
    else:                                           
        for d in CONT:
            c[:, d] += jitter * rng.standard_normal(n)
    ang = np.arctan2(c[:, 1], c[:, 2]) + rng.standard_normal(n) * 2 * np.pi * season_jitter_days / 365.25
    c[:, 1], c[:, 2] = np.sin(ang), np.cos(ang)
    c[:, 0] = np.clip(c[:, 0], None, c_train[:, 0].max())
    return c.astype(np.float32), parent


def augment_events(P, Q, ET, doy, k, sigma, rng):
    Ps, Qs, Es, ds = [P], [Q], [ET], [doy]
    for _ in range(k):
        f = np.exp(sigma * rng.standard_normal(len(P)))[:, None]
        Ps.append(P * f); Qs.append(Q * f); Es.append(ET * f); ds.append(doy)
    return np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Es), np.concatenate(ds)


# --------------------------------------------------------------------------- #
# Forecaster windows and diagnostics
# --------------------------------------------------------------------------- #
def slice_windows(P, Q, stride=6, n_past=60, n_fut=12):
    """72 h windows from (N, 480) events: inputs = past 60 h of P and Q + next 12 h of P;
    target = Q over the next 12 h. Returns arrays plus event ids (split/count by event)."""
    w = n_past + n_fut
    Xp, Pf, y, eid = [], [], [], []
    for e in range(len(P)):
        for s in range(0, P.shape[1] - w + 1, stride):
            Xp.append(np.stack([P[e, s:s + n_past], Q[e, s:s + n_past]], 1))
            Pf.append(P[e, s + n_past:s + w])
            y.append(Q[e, s + n_past:s + w])
            eid.append(e)
    return np.array(Xp), np.array(Pf), np.array(y), np.array(eid)


def nearest_dist(a, ref):
    """Min L2 distance from each row of `a` to `ref` (normalised, flattened events).
    Compare synthetic->train with held-out->train: much smaller values mean memorisation."""
    a, ref = torch.as_tensor(a).flatten(1), torch.as_tensor(ref).flatten(1)
    return torch.cdist(a, ref).min(1).values.numpy()


# --------------------------------------------------------------------------- #
# Example run
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Hydrologically constrained conditional diffusion for flood events.")
    ap.add_argument("--data", type=Path, default=Path("data/events.npz"), help="Observed event archive (NPZ)")
    ap.add_argument("--hourly_csv", type=Path, default=Path("data/hourly.csv"), help="Same chronological hourly CSV as the forecaster")
    ap.add_argument("--output_dir", type=Path, default=Path("outputs"), help="Directory for generated files")
    ap.add_argument("--area_km2", type=float, required=True, help="Upstream catchment drainage area (km²)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--n_synth", type=int, required=True, help="Number of synthetic events to generate")      
    ap.add_argument("--tail_bias", type=float, default=0.0)          
    ap.add_argument("--p_min", type=float, default=0.02)             # Synthetic rainfall below 0.02 mm/h becomes zero    # mm/h; values below are set to zero
    ap.add_argument("--p_scale", type=float, default=1.0)            
    ap.add_argument("--snap_steps", default="2000,4000,6000,8000,16000,20000")           
    ap.add_argument("--val_frac", type=float, default=0.1)          
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--base", type=int, default=64)                 
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.3)            
    ap.add_argument("--indep_jitter", action="store_true")          
    ap.add_argument("--cond_noise", type=float, default=0.15)       
    ap.add_argument("--p_uncond", type=float, default=0.15)         
    ap.add_argument("--aug_copies", type=int, default=8)            
    ap.add_argument("--aug_sigma", type=float, default=0.15)        
    ap.add_argument("--tag", default="run", help="Short identifier for output files")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for path in (a.data, a.hourly_csv):
        if not path.is_file():
            ap.error(f"Input file not found: {path}. See data/README.md.")
    if not a.tag or Path(a.tag).name != a.tag or a.tag in (".", ".."):
        ap.error("--tag must be a simple filename component")
    if not (0 <= a.val_frac < 1 and a.area_km2 > 0 and a.n_synth > 0 and a.steps > 0):
        ap.error("Check validation fraction, basin area, sample count and steps")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    def output(name):
        return a.output_dir / name


    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    # Only load trusted archives: legacy peak_time arrays may use pickle.
    with np.load(a.data, allow_pickle=True) as d:
        required = {"P", "Q", "ET", "doy", "peak_time"}
        if not required.issubset(d.files):
            raise ValueError(f"Missing archive keys: {required - set(d.files)}")
        P, Q, ET, doy = d["P"], d["Q"], d["ET"], d["doy"]
        peak_time = d["peak_time"]
    if P.ndim != 2 or P.shape[1] != L_EVENT or Q.shape != P.shape or ET.shape != P.shape:
        raise ValueError("P, Q and ET must have matching (N, 480) shapes")
    if doy.shape != (len(P),) or peak_time.shape != (len(P),):
        raise ValueError("doy and peak_time must have shape (N,)")
    if not all(np.isfinite(v).all() for v in (P, Q, ET, doy)) or (P < 0).any() or (Q < 0).any() or (Q.max(1) <= 0).any():
        raise ValueError("Events must be finite, with nonnegative P/Q and positive peak Q")

    # Match the forecasting split using the same basin CSV and row order.
    hourly = pd.read_csv(a.hourly_csv, usecols=["time_utc"])
    times = pd.to_datetime(hourly["time_utc"], utc=True, errors="raise")
    if len(times) < 2 or times.isna().any() or not (times.diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly timestamps must be consecutive, unique and chronologically sorted")
    n_train = int(0.70 * len(hourly))
    cut = pd.to_datetime(hourly["time_utc"].iloc[n_train], utc=True)

    print(f"Last forecasting training hour: {hourly['time_utc'].iloc[n_train - 1]}")
    print(f"First forecasting validation hour: {cut}")

    # An event is eligible for diffusion training or validation only
    # if its full window ends before forecasting validation begins.
    pk = pd.to_datetime(peak_time.astype(str), utc=True)
    if pk.isna().any():
        raise ValueError("Invalid event peak timestamps")
    start = pk - pd.Timedelta(hours=PEAK_IDX)
    end_exclusive = pk + pd.Timedelta(hours=L_EVENT - PEAK_IDX)

    pool = np.flatnonzero(end_exclusive <= cut)
    pool = pool[np.argsort(pk[pool].values)]
    te = np.flatnonzero(start >= cut)

    # Reserve the latest eligible events for diffusion validation.
    n_va = int(a.val_frac * len(pool))
    split = len(pool) - n_va
    tr, va = pool[:split], pool[split:]

    dropped = len(P) - len(tr) - len(va) - len(te)
    print(
        f"Chronological split at {cut}: train {len(tr)}, "
        f"diffusion validation {len(va)}, held-out later {len(te)}, "
        f"dropped (straddle cutoff) {dropped}"
    )

    if len(tr) < 2 or len(te) == 0:
        raise ValueError("Need at least two diffusion-training events and one later holdout event")
    metadata = {**vars(a), "forecast_validation_start_utc": str(cut),
                "train_events": len(tr), "validation_events": len(va),
                "heldout_events": len(te), "excluded_events": dropped}
    output(f"run_config_{a.tag}.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n", encoding="utf-8")

    sc = Scaler(a.p_scale).fit(P[tr], Q[tr], doy[tr])
    wb = WaterBalance(a.area_km2).fit_bounds(P[tr], Q[tr], ET[tr].sum(1))
    if wb.scale <= 0:
        raise ValueError("Training water-balance residual range must be positive")
    x_tr, c_tr = sc.encode(P[tr], Q[tr]), sc.cond(P[tr], Q[tr], doy[tr])       # originals: diagnostics and conditions
    if a.aug_copies > 0:
        Pa, Qa, _, da = augment_events(P[tr], Q[tr], ET[tr], doy[tr], a.aug_copies, a.aug_sigma, rng)
        x_fit, c_fit = sc.encode(Pa, Qa), sc.cond(Pa, Qa, da)
        print(f"training set: {len(tr)} events x {a.aug_copies + 1} (amplitude augmentation, sigma {a.aug_sigma})")
    else:
        x_fit, c_fit = x_tr, c_tr
    x_va, c_va = (sc.encode(P[va], Q[va]), sc.cond(P[va], Q[va], doy[va])) if len(va) else (None, None)
    # per-channel clamp for the predicted clean sample: training range of each channel plus a small margin
    x_range = (torch.as_tensor(x_tr.min((0, 2)) - 0.5).view(1, 2, 1), torch.as_tensor(x_tr.max((0, 2)) + 0.5).view(1, 2, 1))
    print("training range per channel [P, Q] (standardised):", x_tr.min((0, 2)).round(2), x_tr.max((0, 2)).round(2))

    diff = Diffusion(device=a.device)
    cond, parent = make_conditions(c_tr, a.n_synth, rng, jitter=a.jitter, tail_bias=a.tail_bias,
                                   correlated=not a.indep_jitter)
    et_sum = torch.as_tensor(ET[tr].sum(1)[parent], dtype=torch.float32)   # ET of the parent event

    retries = {"n": 0, "left": 0}

    def make_set(model, max_tries=8):
        """
        Generate synthetic events and resample invalid events
        using the same conditioning variables and fresh noise,
        up to max_tries additional attempts.
    
        Remaining invalid events are reported and retained
        for subsequent screening.
        """
        Ps_, Qs_ = [], []
    
        for i in range(0, a.n_synth, 32):
            c_b = torch.as_tensor(cond[i:i + 32])
            e_b = et_sum[i:i + 32]
            p_, q_ = generate(
                model, diff, sc, wb, c_b, e_b,
                p_min=a.p_min,
                x_range=x_range,
                device=a.device
            )
            for _ in range(max_tries):
                excess = wb.excess(
                    p_, q_, e_b.to(p_.device)
                )
                bad = (
                    ~torch.isfinite(p_).all(dim=1)
                    | ~torch.isfinite(q_).all(dim=1)
                    | ~torch.isfinite(excess)
                    | (excess > 0)
                )
                if not bad.any():
                    break
                retries["n"] += int(bad.sum())
                pb, qb = generate(
                    model, diff, sc, wb,
                    c_b[bad.cpu()],
                    e_b[bad.cpu()],
                    p_min=a.p_min,
                    x_range=x_range,
                    device=a.device
                )
                p_[bad], q_[bad] = pb, qb
            # Final validity check after resampling
            excess = wb.excess(
                p_, q_, e_b.to(p_.device)
            )
            bad = (
                ~torch.isfinite(p_).all(dim=1)
                | ~torch.isfinite(q_).all(dim=1)
                | ~torch.isfinite(excess)
                | (excess > 0)
            )
            retries["left"] += int(bad.sum())
            Ps_.append(p_.cpu())
            Qs_.append(q_.cpu())
    return torch.cat(Ps_), torch.cat(Qs_)

    D_loo = torch.cdist(torch.as_tensor(x_tr).flatten(1), torch.as_tensor(x_tr).flatten(1))
    D_loo.fill_diagonal_(float("inf"))
    d_loo5 = float(np.percentile(D_loo.min(1).values.numpy(), 5))

    def on_snap(model, step):                                      
        P_s, Q_s = make_set(model)
        d = nearest_dist(sc.encode(P_s.numpy(), Q_s.numpy()), x_tr)
        print(f"[snapshot {step}] near-copy share (< 5th pct of train LOO distances): {np.mean(d < d_loo5):.0%}"
              f" | median NN dist {np.median(d):.1f}")
        np.savez(output(f"synthetic_events_{a.tag}_step{step}.npz"), P=P_s.numpy(), Q=Q_s.numpy(), cond=cond, parent=parent,
                 train_idx=tr, test_idx=te, val_idx=va)

    snaps = {int(v) for v in a.snap_steps.split(",") if v.strip()}
    ema = train(UNet1D(base=a.base, p_drop=a.dropout), x_fit, c_fit, steps=a.steps, device=a.device,
                snap_steps=snaps, on_snap=on_snap, x_val=x_va, c_val=c_va, weight_decay=a.weight_decay,
                cond_noise=a.cond_noise, p_uncond=a.p_uncond)
    retries["n"] = retries["left"] = 0
    Ps, Qs = make_set(ema)
    print(f"water-balance resampling: {retries['n']} re-draws; {retries['left']} events still outside the bounds")

    if ema.best is not None:                                       
        ema_best = copy.deepcopy(ema); ema_best.load_state_dict(ema.best[2])
        P_b, Q_b = make_set(ema_best)
        print(f"lowest validation loss {ema.best[0]:.4f} at step {ema.best[1]}")
        np.savez(output(f"synthetic_events_{a.tag}_bestval.npz"), P=P_b.numpy(), Q=Q_b.numpy(), cond=cond, parent=parent,
                 train_idx=tr, test_idx=te, val_idx=va)

    # DIAGNOSTIC ONLY:
    # These synthetic events use held-out event conditions.
    # Do not use them for forecasting training augmentation.
    rep_n = 10
    c_new = np.repeat(sc.cond(P[te], Q[te], doy[te]), rep_n, 0)
    et_new = torch.as_tensor(np.repeat(ET[te].sum(1), rep_n), dtype=torch.float32)
    Pn, Qn = [], []
    for i in range(0, len(c_new), 32):
        p_, q_ = generate(ema, diff, sc, wb, torch.as_tensor(c_new[i:i + 32]), et_new[i:i + 32],
                          p_min=a.p_min, x_range=x_range, device=a.device)
        Pn.append(p_.cpu()); Qn.append(q_.cpu())
    Pn, Qn = torch.cat(Pn), torch.cat(Qn)
    d_new = nearest_dist(sc.encode(Pn.numpy(), Qn.numpy()), x_tr)
    d_te = nearest_dist(sc.encode(P[te], Q[te]), x_tr)
    print(f"[novel conditions] synthetic->train median {np.median(d_new):.1f}, share below 5th pct of LOO {np.mean(d_new < d_loo5):.0%}"
          f" | held-out real->train median {np.median(d_te):.1f}, share {np.mean(d_te < d_loo5):.0%}")
    np.savez(output(f"synthetic_events_{a.tag}_testcond.npz"), P=Pn.numpy(), Q=Qn.numpy(), cond=c_new, train_idx=tr, test_idx=te, val_idx=va)

    # raw sampler output (no guidance, no projection) with the same conditions: separates model error from the constraint
    U = []
    for i in range(0, a.n_synth, 32):
        x = sample(ema, diff, sc, None, torch.as_tensor(cond[i:i + 32]), et_sum[i:i + 32], x_range=x_range, device=a.device)
        p, q = sc.decode(x)
        U.append((torch.where(p < a.p_min, torch.zeros_like(p), p).cpu(), q.cpu()))
    np.savez(output(f"synthetic_events_{a.tag}_unconstrained.npz"), P=torch.cat([u[0] for u in U]).numpy(),
             Q=torch.cat([u[1] for u in U]).numpy(), cond=cond, parent=parent, train_idx=tr, test_idx=te, val_idx=va)
    torch.save(ema.state_dict(), output(f"ema_{a.tag}.pt"))
    pd.DataFrame(ema.history, columns=["step", "train_loss", "val_loss"]).to_csv(output(f"training_history_{a.tag}.csv"), index=False)

    print("water-balance violation rate (synthetic):", wb.violation_rate(Ps, Qs, et_sum))
    ex = wb.excess(Ps, Qs, et_sum)
    print(f"  violating events: {int((ex > 0).sum())} | max excess: {ex.max().item():.1f} mm | bound width: {wb.scale:.1f} mm")
    print("water-balance violation rate (observed test):",
          wb.violation_rate(*map(torch.as_tensor, (P[te], Q[te], ET[te].sum(1)))))
    xs = sc.encode(Ps.numpy(), Qs.numpy())
    print("median NN dist synth->train:", np.median(nearest_dist(xs, x_tr)),
          "| test->train:", np.median(nearest_dist(sc.encode(P[te], Q[te]), x_tr)))

    np.savez(output(f"synthetic_events_{a.tag}.npz"), P=Ps.numpy(), Q=Qs.numpy(), cond=cond, parent=parent,
             water_balance_excess=ex.numpy(),
             train_idx=tr, test_idx=te, val_idx=va)
    # Diagnostic only: the downstream forecaster uses its own peak-centered cropping and stride.
    Xp, Pf, y, eid = slice_windows(Ps.numpy(), Qs.numpy())
    print("synthetic windows:", Xp.shape, "from", len(Ps), "events")
