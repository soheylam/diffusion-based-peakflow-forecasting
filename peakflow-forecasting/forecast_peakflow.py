from pathlib import Path
import argparse
import json
import hashlib
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ========================================================================= #
# 1. CONFIGURATION & GPU SETUP
# ========================================================================= #
INPUT_CSV = Path('data/hourly.csv')
SYN_NPZ = Path('data/synthetic_events_filtered.npz')
EVENTS_NPZ = Path('data/events.npz')
OUT_DIR = Path('outputs')
MODEL_MODE = 'deterministic'
P_COL = 'P_basin_mm'
Q_COL = 'Q_m3s'
P_KEY = 'P'
Q_KEY = 'Q'

LOOKBACK = 60
HORIZON = 12
POOL_PERCENTAGES = (0, 15, 25, 35, 45, 55, 65, 75, 85, 100)  
POOL_SEED = 2026  # choose the same fixed subset for all forecaster seeds and modes
LEAD_HOURS_TO_REPORT = (1, 3, 6, 12)
TAUS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.80, 0.90, 0.95, 0.99]

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
TRAIN_BATCH_SIZE = 256 if USE_CUDA else 64
EVAL_BATCH_SIZE = 256 if USE_CUDA else 64
EPOCHS = 50
PATIENCE = 10                 
LR = 5e-4
SEEDS = (42, )
REAL_TRAIN_STRIDE = 2
MIN_SIGMA = 1e-3              
SYN_STRIDE = 1

# Synthetic events: peak is at hour 168 of the 480 h event. Crop = [peak - BEFORE, peak + AFTER).
PEAK_IDX = 168
PEAK_TOLERANCE_H = 24
CROP_BEFORE_H, CROP_AFTER_H = 120, 24
EVENT_AFTER_PEAK_H = 312      

STRICT_PROVENANCE = True
ALLOW_LEAKY_SYNTHETIC = False  
HIGH_FLOW_PERCENTILE = 95      
CALM_PERCENTILE = 50           


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if USE_CUDA:
        torch.cuda.manual_seed_all(seed)


# ========================================================================= #
# 2. DATA PREPARATION (CACHED ONCE FOR ALL RUNS)
# ========================================================================= #
def create_windows(P_arr, Q_arr, lookback=LOOKBACK, horizon=HORIZON, stride=1):
    """Consecutive hourly values -> (past (N, lookback, 2), future P (N, horizon, 1), target Q (N, horizon)).
    Windows with non-finite P or Q are excluded."""
    p = np.asarray(P_arr, dtype=np.float32)
    q = np.asarray(Q_arr, dtype=np.float32)
    length = lookback + horizon
    empty = (np.empty((0, lookback, 2), dtype=np.float32),
             np.empty((0, horizon, 1), dtype=np.float32),
             np.empty((0, horizon), dtype=np.float32))
    if len(p) != len(q):
        raise ValueError('Precipitation and discharge have different lengths.')
    if len(p) < length:
        return empty

    bad = ~(np.isfinite(p) & np.isfinite(q))
    counts = np.r_[0, np.cumsum(bad, dtype=np.int64)]
    starts = np.arange(0, len(p) - length + 1, stride, dtype=np.int64)
    starts = starts[(counts[starts + length] - counts[starts]) == 0]
    if len(starts) == 0:
        return empty

    pwin = np.lib.stride_tricks.sliding_window_view(p, length)[starts]
    qwin = np.lib.stride_tricks.sliding_window_view(q, length)[starts]
    past = np.stack([pwin[:, :lookback], qwin[:, :lookback]], axis=-1)
    future = pwin[:, lookback:, None].copy()
    target = qwin[:, lookback:].copy()
    return past, future, target


def audit_synthetic_provenance(df, n_train, syn):
    """Every diffusion TRAIN event (its whole 480 h window) must end before the forecaster train cutoff.
    Returns (ok, message). This checks which events the diffusion model was trained on, not how it was trained."""
    if 'train_idx' not in syn.files:
        return False, 'the synthetic file has no train_idx: cannot verify which events the diffusion model saw'
    if not EVENTS_NPZ.is_file():
        return False, f'Observed event archive not found: {EVENTS_NPZ}'
    if 'time_utc' not in df.columns:
        return False, 'the CSV has no time_utc column'
    with np.load(EVENTS_NPZ, allow_pickle=True) as ev:
        if 'peak_time' not in ev.files:
            return False, 'events.npz has no peak_time (rebuild it with build_events.py)'
        peak_times = pd.to_datetime(ev['peak_time'].astype(str), utc=True, errors='coerce')
    train_ix = np.asarray(syn['train_idx'], dtype=int)
    if len(train_ix) == 0 or train_ix.min() < 0 or train_ix.max() >= len(peak_times):
        return False, 'train_idx does not fit events.npz (synthetic file generated from a different events.npz?)'
    if peak_times[train_ix].isna().any():
        return False, 'some diffusion training events have unreadable peak times'
    cutoff = pd.to_datetime(df['time_utc'].iloc[n_train], utc=True)
    # The exclusive event end is compared with the first validation hour.
    if 'val_idx' in syn.files:
        val_ix = np.asarray(syn['val_idx'], dtype=int)
        if val_ix.ndim != 1 or (len(val_ix) and (val_ix.min() < 0 or val_ix.max() >= len(peak_times))):
            return False, 'Invalid diffusion validation indices'
        if np.intersect1d(train_ix, val_ix).size:
            return False, 'Diffusion train and validation indices overlap'
        train_ix = np.concatenate([train_ix, val_ix])
    else:
        print('  [Provenance note] val_idx absent; only diffusion training indices can be audited.')
    if peak_times[train_ix].isna().any():
        return False, 'Unreadable diffusion development event timestamps'
    window_end = peak_times[train_ix] + pd.Timedelta(hours=EVENT_AFTER_PEAK_H)
    late = np.asarray(window_end > cutoff)
    if late.any():
        return False, (f'{int(late.sum())}/{len(train_ix)} diffusion development events extend past the forecaster '
                       f'train cutoff ({cutoff:%Y-%m-%d}): the diffusion model saw validation/test-period data')
    return True, 'all supplied diffusion development events end by the first forecasting validation hour'


def _cache_tensor(array, label):
    arr = np.ascontiguousarray(array, dtype=np.float32)
    mb = arr.nbytes / (1024 ** 2)
    print(f'  Caching {label:<8} {str(arr.shape):>18} | {mb:7.1f} MiB -> {DEVICE}', flush=True)
    try:
        return torch.from_numpy(arr).to(DEVICE)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(f'Insufficient GPU VRAM while caching {label} ({mb:.1f} MiB). '
                           'Close other GPU jobs or use smaller arrays.') from exc


def prepare_base_datasets():
    """Load windows once and cache train/validation/test tensors on the device.
    Real train stride 2; validation/test stride 1; synthetic stride SYN_STRIDE."""
    t0 = time.perf_counter()
    print('\n[Data] Loading CSV & NPZ, caching valid windows on device...', flush=True)
    if not Path(INPUT_CSV).is_file():
        raise FileNotFoundError(f'Input CSV not found: {INPUT_CSV}')
    if not SYN_NPZ.is_file():
        raise FileNotFoundError(f'Synthetic NPZ not found: {SYN_NPZ}')

    df = pd.read_csv(INPUT_CSV)
    if 'time_utc' not in df:
        raise ValueError('Hourly CSV must contain time_utc.')
    timestamps = pd.to_datetime(df['time_utc'], utc=True, errors='raise')
    if timestamps.isna().any() or not timestamps.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('CSV must contain unique, ordered, consecutive UTC hourly rows; do not silently reorder.')
    for col in (P_COL, Q_COL):
        if col not in df.columns:
            raise KeyError(f'Missing required CSV column {col!r}; found {list(df.columns)}')
    p_obs = df[P_COL].to_numpy(dtype=np.float32)
    q_obs = df[Q_COL].to_numpy(dtype=np.float32)
    n = len(p_obs)
    n_train, n_val = int(0.70 * n), int(0.85 * n)
    print(f'  Hourly rows: {n:,} | train cutoff {n_train:,} | validation cutoff {n_val:,}', flush=True)

    p_tr, q_tr = p_obs[:n_train], q_obs[:n_train]
    p_va, q_va = p_obs[n_train:n_val], q_obs[n_train:n_val]
    p_te, q_te = p_obs[n_val:], q_obs[n_val:]

    p_mean, p_std = float(np.nanmean(p_tr)), float(np.nanstd(p_tr) + 1e-8)
    q_mean, q_std = float(np.nanmean(q_tr)), float(np.nanstd(q_tr) + 1e-8)
    if not all(np.isfinite([p_mean, p_std, q_mean, q_std])) or p_std < 1e-8 or q_std < 1e-8:
        raise ValueError('Invalid normalization statistics in the real training split.')
    norm_p = lambda x: (x - p_mean) / p_std
    norm_q = lambda x: (x - q_mean) / q_std

    print('  Building real 72-h windows (train stride 2; val/test stride 1)...', flush=True)
    xp_tr, xf_tr, y_tr = create_windows(norm_p(p_tr), norm_q(q_tr), stride=REAL_TRAIN_STRIDE)
    xp_va, xf_va, y_va = create_windows(norm_p(p_va), norm_q(q_va), stride=1)
    xp_te, xf_te, y_te = create_windows(norm_p(p_te), norm_q(q_te), stride=1)
    if min(len(y_tr), len(y_va), len(y_te)) == 0:
        raise ValueError('One of the real data splits has no usable 72-h windows.')

    with np.load(SYN_NPZ) as syn:
        if P_KEY not in syn.files or Q_KEY not in syn.files:
            raise KeyError(f'Synthetic NPZ needs P and Q arrays; found: {syn.files}')
        p_syn = syn[P_KEY].astype(np.float32)
        q_syn = syn[Q_KEY].astype(np.float32)
        if p_syn.shape != q_syn.shape or p_syn.ndim != 2 or p_syn.shape[1] != 480:
            raise ValueError(f'Synthetic arrays must match (N, L): P={p_syn.shape}, Q={q_syn.shape}')
        provenance_ok, message = audit_synthetic_provenance(df, n_train, syn)

    print(f'  [Provenance audit] {"PASS" if provenance_ok else "FAIL"}: {message}', flush=True)
    if not provenance_ok:
        if STRICT_PROVENANCE and not ALLOW_LEAKY_SYNTHETIC:
            raise RuntimeError(
                'Synthetic-data provenance check failed (' + message + '). Regenerate the synthetic events with a '
                'diffusion model trained only on events that end before the forecaster train cutoff, or set '
                'ALLOW_LEAKY_SYNTHETIC = True for debugging only.')
        print('  [LEAKAGE WARNING] Running with ALLOW_LEAKY_SYNTHETIC: results are NOT valid evidence of '
              'augmentation benefit.', flush=True)

    xp_list, xf_list, y_list = [], [], []
    kept_events, n_before, n_contain, n_after = 0, 0, 0, 0
    event_ids = []
    for event_id, (p_ev, q_ev) in enumerate(zip(p_syn, q_syn)):
        if not (np.isfinite(p_ev).all() and np.isfinite(q_ev).all()):
            continue
        peak_hr = int(np.argmax(q_ev))
        if abs(peak_hr - PEAK_IDX) > PEAK_TOLERANCE_H:
            continue
        start, end = max(0, peak_hr - CROP_BEFORE_H), min(len(q_ev), peak_hr + CROP_AFTER_H)
        xp, xf, yy = create_windows(norm_p(p_ev[start:end]), norm_q(q_ev[start:end]), stride=SYN_STRIDE)
        if len(yy):
            event_ids.append(np.full(len(yy), event_id, dtype=int))
            kept_events += 1
            xp_list.append(xp); xf_list.append(xf); y_list.append(yy)
            tgt_start = start + np.arange(len(yy)) * SYN_STRIDE + LOOKBACK      
            tgt_end = tgt_start + HORIZON
            n_before += int(np.sum(tgt_end <= peak_hr))                          
            n_after += int(np.sum(tgt_start > peak_hr))                          
            n_contain += int(np.sum((tgt_end > peak_hr) & (tgt_start <= peak_hr)))
    if not y_list:
        raise ValueError('No usable synthetic windows after quality filtering.')
    xp_syn, xf_syn, y_syn = (np.concatenate(a, axis=0) for a in (xp_list, xf_list, y_list))
    tot = len(y_syn)
    print(f'  Real train {len(y_tr):,} windows | Synthetic {tot:,} ({kept_events}/{len(q_syn)} events) | '
          f'Val {len(y_va):,} | Test {len(y_te):,}', flush=True)
    print(f'  Synthetic targets: {n_before / tot:.0%} before the peak (rising limb) | '
          f'{n_contain / tot:.0%} contain the peak | {n_after / tot:.0%} after the peak (recession)', flush=True)

    cached = {
        'Xp_tr': _cache_tensor(xp_tr, 'Xp_tr'), 'Xf_tr': _cache_tensor(xf_tr, 'Xf_tr'),
        'Y_tr': _cache_tensor(y_tr, 'Y_tr'),
        'Xp_syn': _cache_tensor(xp_syn, 'Xp_syn'), 'Xf_syn': _cache_tensor(xf_syn, 'Xf_syn'),
        'Y_syn': _cache_tensor(y_syn, 'Y_syn'),
        'Xp_va': _cache_tensor(xp_va, 'Xp_va'), 'Xf_va': _cache_tensor(xf_va, 'Xf_va'),
        'Y_va': _cache_tensor(y_va, 'Y_va'),
        'Xp_te': _cache_tensor(xp_te, 'Xp_te'), 'Xf_te': _cache_tensor(xf_te, 'Xf_te'),
        'Y_te': y_te,                                       # test observations stay on the CPU
        'stats': dict(p_mean=p_mean, p_std=p_std, q_mean=q_mean, q_std=q_std),
        'provenance_ok': provenance_ok,
        'event_ids': np.concatenate(event_ids),
    }
    if USE_CUDA:
        print(f'  Device VRAM allocated: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB', flush=True)
    print(f'  [Data] Ready in {time.perf_counter() - t0:.1f}s', flush=True)
    return cached


# ========================================================================= #
# 3. TRANSFORMER & GAUSSIAN MAXIMUM-LIKELIHOOD MODEL
# ========================================================================= #
class HydroTransformer(nn.Module):
    def __init__(self, mode='deterministic', taus=TAUS, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        if mode not in ('deterministic', 'probabilistic'):
            raise ValueError(f'Unknown mode {mode!r}')
        self.mode = mode
        self.taus = taus
        self.past_proj = nn.Linear(2, d_model)
        self.future_proj = nn.Linear(1, d_model)
        self.past_pos = nn.Parameter(torch.randn(1, LOOKBACK, d_model) * 0.02)
        self.future_pos = nn.Parameter(torch.randn(1, HORIZON, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                                               dropout=dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                                               dropout=dropout, batch_first=True, activation='gelu')
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        if mode == 'deterministic':
            self.head = nn.Linear(d_model, 1)
        else:
            self.head = nn.Linear(d_model, 2)          # Gaussian parameters: mean offset and raw std
            # Standard-normal z-score of every reported quantile level (used only for evaluation).
            z = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(taus, dtype=torch.float32))
            self.register_buffer('z_taus', z.view(1, 1, -1))

    def forward(self, x_past, x_future):
        last_q = x_past[:, -1:, 1]  # (B, 1), normalized
        memory = self.encoder(self.past_proj(x_past) + self.past_pos)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(HORIZON, device=x_past.device)
        dec_out = self.decoder(tgt=self.future_proj(x_future) + self.future_pos, memory=memory, tgt_mask=tgt_mask)
        raw = self.head(dec_out)
        if self.mode == 'deterministic':
            return last_q + raw.squeeze(-1)  # (B, 12)

        mu = last_q + raw[..., 0]                      
        sigma = F.softplus(raw[..., 1]) + MIN_SIGMA    
        return torch.stack([mu, sigma], dim=-1)        

    def to_quantiles(self, dist_params):
        mu, sigma = dist_params[..., 0:1], dist_params[..., 1:2]
        return mu + sigma * self.z_taus


class GaussianNLLLoss(nn.Module):
    """Negative log-likelihood of the target under the predicted Gaussian, averaged over batch and lead hours.
    Minimizing it is maximum-likelihood estimation."""

    def forward(self, dist_params, target_y):
        mu, sigma = dist_params[..., 0], dist_params[..., 1]
        z = (target_y - mu) / sigma
        return (torch.log(sigma) + 0.5 * z ** 2 + 0.5 * math.log(2.0 * math.pi)).mean()


def _validation_loss(model, criterion, cached):
    total, count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for a in range(0, len(cached['Y_va']), EVAL_BATCH_SIZE):
            b = min(a + EVAL_BATCH_SIZE, len(cached['Y_va']))
            loss = criterion(model(cached['Xp_va'][a:b], cached['Xf_va'][a:b]), cached['Y_va'][a:b])
            total += loss.item() * (b - a)
            count += b - a
    return total / count


class Cycler:
    def __init__(self, n, device):
        self.n, self.device = n, device
        self.perm, self.pos = torch.randperm(n, device=device), 0

    def take(self, k):
        out = []
        while k > 0:
            if self.pos >= self.n:
                self.perm, self.pos = torch.randperm(self.n, device=self.device), 0
            m = min(k, self.n - self.pos)
            out.append(self.perm[self.pos:self.pos + m])
            self.pos += m
            k -= m
        return torch.cat(out)
def train_model(cached, indices_syn, seed, histories, batch_size=None):
    batch_size = TRAIN_BATCH_SIZE if batch_size is None else batch_size
    seed_everything(seed)
    t0 = time.perf_counter()
    n_real = len(cached['Y_tr'])
    n_add = len(indices_syn)
    pool = []
    for key in ('Xp', 'Xf', 'Y'):
        real = cached[key + '_tr']
        if n_add:
            real = torch.cat((real, cached[key + '_syn'][indices_syn]), dim=0)
        pool.append(real)
    pool_size = len(pool[2])
    steps_per_epoch = math.ceil(pool_size / batch_size)
    print(f'[RUN] {MODEL_MODE} | {n_real:,} real + {n_add:,} synthetic | '
          f'{steps_per_epoch} updates/epoch | seed {seed}', flush=True)

    model = HydroTransformer(mode=MODEL_MODE, taus=TAUS, d_model=64, nhead=4, num_layers=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = GaussianNLLLoss() if MODEL_MODE == "probabilistic" else nn.MSELoss()
    pool_cycle = Cycler(pool_size, DEVICE)
    best_val_loss, best_weights, best_epoch, stale = float('inf'), None, 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps_per_epoch):
            indices = pool_cycle.take(batch_size)
            xp, xf, yy = (tensor[indices] for tensor in pool)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xp, xf), yy)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item()

        val_loss = _validation_loss(model, criterion, cached)
        histories.append(dict(Mode=MODEL_MODE, Seed=seed, Syn_Ratio=n_add / n_real, Epoch=epoch,
                              Train_Loss=loss_sum / steps_per_epoch, Val_Loss=val_loss))
        if np.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss, best_epoch, stale = val_loss, epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f'  Epoch {epoch:02d}/{EPOCHS} | train {loss_sum / steps_per_epoch:.5f} | '
                  f'val {val_loss:.5f} | {time.perf_counter() - t0:.1f}s', flush=True)
        if stale >= PATIENCE:
            print(f'  Early stop at epoch {epoch} (best epoch {best_epoch}).', flush=True)
            break

    if best_weights is None:
        raise RuntimeError('No finite validation loss was obtained; model weights not selected.')
    model.load_state_dict(best_weights)
    return model, best_epoch


def score(model, cached, split):
    model.eval()
    values = cached['Y_' + split]
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    scale = cached['stats']['q_std']
    offset = cached['stats']['q_mean']
    obs = values[:, -1].astype(np.float64) * scale + offset
    threshold = np.percentile(values, HIGH_FLOW_PERCENTILE) * float(scale) + offset
    # Compare in normalized units to handle percentile ties before unit conversion.
    mask = values[:, -1] >= np.percentile(values, HIGH_FLOW_PERCENTILE)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(obs), EVAL_BATCH_SIZE):
            batch = slice(start, start + EVAL_BATCH_SIZE)
            out = model(cached['Xp_' + split][batch], cached['Xf_' + split][batch])
            predictions.append(out[:, -1].cpu().numpy())
    output = np.concatenate(predictions).astype(np.float64)
    distribution_scores = {}
    if model.mode == 'probabilistic':
        pred = output[:, 0] * scale + offset
        sigma = output[:, 1] * scale
        if not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError('Invalid Gaussian forecast standard deviations.')
        z = (obs - pred) / sigma
        erf = np.fromiter((math.erf(v / math.sqrt(2)) for v in z), dtype=float, count=len(z))
        crps = sigma * (z * erf + np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi))
        distribution_scores = dict(High95_CRPS=crps[mask].mean(), Overall_CRPS=crps.mean())
    else:
        pred = output * scale + offset
    err = pred - obs
    denom = np.sum((obs[mask] - obs[mask].mean()) ** 2)
    if mask.sum() < 2 or denom <= 0 or not np.isfinite(err).all():
        raise ValueError(f'Cannot score high-flow NSE for split {split}.')
    return dict(High95_NSE=1 - np.sum(err[mask] ** 2) / denom,
                High95_RMSE=np.sqrt(np.mean(err[mask] ** 2)),
                Overall_RMSE=np.sqrt(np.mean(err ** 2)), High95_N=int(mask.sum()),
                Threshold_m3s=threshold, **distribution_scores)


def safe_nse(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if y.size < 2:
        return np.nan
    denom = np.sum((y - np.mean(y)) ** 2)
    return float(1 - np.sum((y - p) ** 2) / denom) if denom > 1e-12 else np.nan


def safe_kge(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if y.size < 2 or np.std(y) <= 1e-12 or abs(np.mean(y)) <= 1e-12 or np.std(p) <= 1e-12:
        return np.nan
    r = np.corrcoef(y, p)[0, 1]
    alpha = np.std(p) / np.std(y)
    beta = np.mean(p) / np.mean(y)
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def deterministic_metrics(y, p):
    y, p = np.asarray(y, dtype=np.float64).ravel(), np.asarray(p, dtype=np.float64).ravel()
    good = np.isfinite(y) & np.isfinite(p)
    y, p = y[good], p[good]
    if y.size == 0:
        return dict(N=0, RMSE=np.nan, MAE=np.nan, Bias=np.nan, NSE=np.nan, KGE=np.nan, R=np.nan)
    error = p - y
    r = (float(np.corrcoef(y, p)[0, 1])
         if y.size > 1 and np.std(y) > 1e-12 and np.std(p) > 1e-12 else np.nan)
    return dict(N=int(y.size), RMSE=float(np.sqrt(np.mean(error ** 2))), MAE=float(np.mean(np.abs(error))),
                Bias=float(np.mean(error)), NSE=safe_nse(y, p), KGE=safe_kge(y, p), R=r)


def probabilistic_metrics(y, q, taus=TAUS):
    """Quantile score/coverage for 1-D targets and 2-D quantile forecasts."""
    y = np.asarray(y, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).reshape(-1, len(taus))
    if y.size == 0:
        return {k: np.nan for k in ('Pinball', 'CRPS_approx', 'PICP_90', 'PICP_50', 'Sharpness_90', 'Sharpness_50')}
    tau = np.asarray(taus, dtype=np.float64)
    e = y[:, None] - q
    pb = np.maximum(tau[None, :] * e, (tau[None, :] - 1.0) * e)
    # Trapezoidal approximation to CRPS = 2 * integral_0^1 pinball(tau) d(tau); endpoints use the end quantiles.
    low_endpoint = np.maximum(q[:, 0] - y, 0.0)
    hi_endpoint = np.maximum(y - q[:, -1], 0.0)
    tau_ext = np.r_[0.0, tau, 1.0]
    pb_ext = np.column_stack((low_endpoint, pb, hi_endpoint))
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    crps = 2.0 * trapz(pb_ext, x=tau_ext, axis=1)
    i05, i25, i75, i95 = [taus.index(t) for t in (0.05, 0.25, 0.75, 0.95)]
    return dict(Pinball=float(pb.mean()), CRPS_approx=float(crps.mean()),
                PICP_90=float(np.mean((q[:, i05] <= y) & (y <= q[:, i95]))),
                PICP_50=float(np.mean((q[:, i25] <= y) & (y <= q[:, i75]))),
                Sharpness_90=float(np.mean(q[:, i95] - q[:, i05])),
                Sharpness_50=float(np.mean(q[:, i75] - q[:, i25])))


def predict_test(model, cached):
    """Return observed discharge and test predictions in m3/s; inference is chunked."""
    model.eval()
    predictions = []
    with torch.inference_mode():
        for a in range(0, len(cached['Xp_te']), EVAL_BATCH_SIZE):
            b = min(len(cached['Xp_te']), a + EVAL_BATCH_SIZE)
            out = model(cached['Xp_te'][a:b], cached['Xf_te'][a:b])
            if model.mode == 'probabilistic':
                out = model.to_quantiles(out)          # Gaussian -> quantiles at TAUS for the metrics
            predictions.append(out.cpu().numpy())
    if not predictions:
        raise ValueError('No test examples to evaluate.')
    stats = cached['stats']
    pred = np.concatenate(predictions, axis=0) * stats['q_std'] + stats['q_mean']
    obs = cached['Y_te'] * stats['q_std'] + stats['q_mean']
    return obs, pred


def evaluate_predictions(obs, pred, mode, ratio, high_thr):
    rows = []
    leads = [(h, h - 1) for h in LEAD_HOURS_TO_REPORT] + [('ALL_12_LEADS', None)]
    high_windows = obs.max(axis=1) >= high_thr
    for lead, idx in leads:
        if idx is None:
            truth, forecast = obs.ravel(), point_pred.ravel()
            qvals = None if mode == 'deterministic' else pred.reshape(-1, len(TAUS))
        else:
            truth, forecast = obs[:, idx], point_pred[:, idx]
            qvals = None if mode == 'deterministic' else pred[:, idx, :]
        mask = truth >= high_thr
        whole = deterministic_metrics(truth, forecast)
        high = deterministic_metrics(truth[mask], forecast[mask])
        row = dict(Mode=mode, Syn_Ratio=float(ratio), Syn_Pct=f'{ratio:.2%}',
                   Lead_Hour=lead, High95_Threshold_m3s=float(high_thr), **whole)
        row.update({f'High95_{k}': v for k, v in high.items()})
        row['Peak95_NSE'] = high['NSE']      # legacy name kept for compatibility
        row['Peak95_N'] = high['N']
        if mode == 'probabilistic':
            qm = probabilistic_metrics(truth, qvals)
            hqm = probabilistic_metrics(truth[mask], qvals[mask])
            row.update(qm)
            row.update({f'High95_{k}': v for k, v in hqm.items()})
            row['Tail95_Pinball'] = hqm['Pinball']
        rows.append(row)

    true_peak = obs.max(axis=1)
    pred_peak = point_pred.max(axis=1)
    rel_peak_err = 100.0 * (pred_peak - true_peak) / np.maximum(true_peak, 1.0)
    time_err = np.abs(point_pred.argmax(axis=1) - obs.argmax(axis=1))
    calm = true_peak < np.percentile(true_peak, CALM_PERCENTILE)
    calm_err = point_pred[calm] - obs[calm]
    not_high = ~high_windows
    peak_row = dict(Mode=mode, Syn_Ratio=float(ratio), Syn_Pct=f'{ratio:.2%}',
                    N_Windows=len(obs), N_HighFlow_Windows=int(high_windows.sum()),
                    Peak_Rel_Bias_Pct=float(np.mean(rel_peak_err)),
                    Peak_Abs_Rel_Error_Pct=float(np.mean(np.abs(rel_peak_err))),
                    Peak_Abs_Timing_Error_h=float(np.mean(time_err)),
                    High95_Peak_Abs_Rel_Error_Pct=(float(np.mean(np.abs(rel_peak_err[high_windows])))
                                                   if high_windows.any() else np.nan),
                    High95_Peak_Abs_Timing_Error_h=(float(np.mean(time_err[high_windows]))
                                                    if high_windows.any() else np.nan),
                    Calm_Bias=float(np.mean(calm_err)) if calm.any() else np.nan,
                    Calm_RMSE=float(np.sqrt(np.mean(calm_err ** 2))) if calm.any() else np.nan,
                    False_High_Rate=float(np.mean(pred_peak[not_high] >= high_thr)) if not_high.any() else np.nan)
    return rows, peak_row


# ========================================================================= #
# 4. RUN THE SWEEP
# ========================================================================= #
def aggregate_over_seeds(df, keys):
    """Mean and standard deviation across seeds for every numeric column."""
    num = [c for c in df.columns if c not in keys + ['Seed'] and pd.api.types.is_numeric_dtype(df[c])]
    grouped = df.groupby(keys, sort=False)
    return (grouped[num].mean().reset_index(),
            grouped[num].std(ddof=1).reset_index().fillna(0.0))


def print_metric_tables(metrics, pooled, peaks, threshold):
    print(f'\n[TEST HIGH FLOW] Q >= {threshold:.2f} m3/s (P{HIGH_FLOW_PERCENTILE} of observed TEST targets).',
          flush=True)
    whole_cols = ['Mode', 'Syn_Pct', 'Lead_Hour', 'N', 'RMSE', 'MAE', 'Bias', 'NSE', 'KGE', 'R']
    high_cols = ['Mode', 'Syn_Pct', 'Lead_Hour', 'High95_N', 'High95_RMSE', 'High95_MAE', 'High95_Bias',
                 'High95_NSE', 'High95_KGE', 'High95_R']
    for title, data, cols in (('ALL OBSERVED TEST FLOWS | EACH LEAD (mean over seeds)', metrics, whole_cols),
                              ('HIGH FLOWS ONLY | EACH LEAD', metrics, high_cols),
                              ('ALL OBSERVED TEST FLOWS | POOLED 12 LEADS', pooled, whole_cols),
                              ('HIGH FLOWS ONLY | POOLED 12 LEADS', pooled, high_cols)):
        print('\n=== ' + title + ' ===', flush=True)
        print(data[cols].round(3).to_string(index=False), flush=True)
    prob_cols = ['Mode', 'Syn_Pct', 'Lead_Hour', 'Pinball', 'CRPS_approx', 'PICP_90', 'PICP_50', 'Sharpness_90',
                 'High95_Pinball', 'High95_CRPS_approx', 'High95_PICP_90']
    if (metrics.Mode == 'probabilistic').any():
        print('\n=== PROBABILISTIC ACCURACY | WHOLE & HIGH-FLOW TEST ===', flush=True)
        print(metrics[metrics.Mode == 'probabilistic'][prob_cols].round(3).to_string(index=False), flush=True)
    print('\n=== PEAK / CALM-PERIOD BEHAVIOUR | 12h FORECAST WINDOWS ===', flush=True)
    print('(Calm_Bias and False_High_Rate show whether synthetic mixing distorts normal conditions.)', flush=True)
    print(peaks.round(3).to_string(index=False), flush=True)


def print_seed_summary(mean_df, std_df):
    cols = ['RMSE', 'High95_RMSE', 'NSE', 'High95_NSE']
    m, s = mean_df[mean_df.Lead_Hour == 12], std_df[std_df.Lead_Hour == 12]
    print(f'\n=== +12h SUMMARY: mean (std over {len(SEEDS)} seed(s)) ===', flush=True)
    for mode in m.Mode.unique():
        mm, ss = m[m.Mode == mode].sort_values('Syn_Ratio'), s[s.Mode == mode].sort_values('Syn_Ratio')
        out = pd.DataFrame({'Syn_Pct': mm['Syn_Pct'].to_numpy()})
        for c in cols:
            out[c] = [f'{a:.3f} ({b:.3f})' for a, b in zip(mm[c], ss[c])]
        print(f'\n{mode}\n' + out.to_string(index=False), flush=True)


def augmentation_improvement_table(df_all):
    df = df_all[df_all['Lead_Hour'] == 12].copy()
    records = []
    for mode in ('deterministic', 'probabilistic'):
        frame = df[df['Mode'] == mode].sort_values('Syn_Ratio')
        base_rows = frame[frame['Syn_Ratio'] == 0.0]
        if len(base_rows) != 1:
            continue
        base = base_rows.iloc[0]
        for _, row in frame.iterrows():
            result = {'Mode': mode, 'Syn_Ratio': row['Syn_Ratio'], 'Syn_Pct': row['Syn_Pct']}
            for col in ('RMSE', 'MAE', 'High95_RMSE', 'High95_MAE'):
                den = float(base[col])
                result[col + '_Improvement_Pct'] = (100 * (den - row[col]) / den
                                                    if np.isfinite(den) and den > 0 else np.nan)
            for col in ('NSE', 'High95_NSE', 'KGE', 'High95_KGE'):
                result[col + '_Gain'] = row[col] - base[col]
            if mode == 'probabilistic':
                for col in ('CRPS_approx', 'High95_CRPS_approx', 'Pinball', 'High95_Pinball'):
                    den = float(base[col])
                    result[col + '_Improvement_Pct'] = (100 * (den - row[col]) / den
                                                        if np.isfinite(den) and den > 0 else np.nan)
                for col in ('PICP_90', 'High95_PICP_90'):
                    result[col + '_Calibration_Gap_Change'] = abs(base[col] - .90) - abs(row[col] - .90)
            records.append(result)
    return pd.DataFrame(records)


def main():
    cached = prepare_base_datasets()
    (OUT_DIR / 'normalization.json').write_text(json.dumps(cached['stats'], indent=2))
    ids = cached['event_ids']
    order = np.random.default_rng(POOL_SEED).permutation(np.unique(ids))
    if 0 not in POOL_PERCENTAGES or any(p < 0 or p > 100 for p in POOL_PERCENTAGES):
        raise ValueError('Include the 0% baseline and use percentages within 0â€“100.')
    counts = sorted({round(len(order) * pct / 100) for pct in POOL_PERCENTAGES})
    pd.DataFrame({'Event_ID_in_NPZ': order}).to_csv(OUT_DIR / 'event_selection_order.csv', index=False)
    probabilistic = MODEL_MODE == 'probabilistic'
    metric = 'High95_CRPS' if probabilistic else 'High95_NSE'
    checkpoint_prefix = 'prob' if probabilistic else 'det'
    histories, test_metrics, peak_rows = [], [], []
    observed_test = cached['Y_te'] * cached['stats']['q_std'] + cached['stats']['q_mean']
    high_thr = float(np.percentile(observed_test, HIGH_FLOW_PERCENTILE))
    records = []
    for count in counts:
        idx = np.flatnonzero(np.isin(ids, order[:count]))
        idx_tensor = torch.as_tensor(idx, device=DEVICE)
        for seed in SEEDS:
            started = time.perf_counter()
            model, epoch = train_model(cached, idx_tensor, seed, histories)
            metrics = score(model, cached, 'va')
            records.append(dict(Events=count, Pool_pct=100 * count / len(order),
                                Synthetic_windows=len(idx), Added_pct_of_real=100 * len(idx) / len(cached['Y_tr']),
                                Seed=seed, Best_epoch=epoch, **metrics))
            ratio = len(idx) / len(cached['Y_tr'])
            obs, forecast = predict_test(model, cached)
            rows, peak = evaluate_predictions(obs, forecast, MODEL_MODE, ratio, high_thr)
            for row in rows + [peak]:
                row.update(Seed=seed, Best_Epoch=epoch, Events=count, Pool_pct=100 * count / len(order), Synthetic_windows=len(idx))
            test_metrics.extend(rows)
            peak_rows.append(peak)
            lead = next(row for row in rows if row['Lead_Hour'] == 12)
            print(f"[DONE] {MODEL_MODE} | Syn={ratio:.2%} | seed {seed} | +12h RMSE {lead['RMSE']:.2f}, "
                  f"High95 RMSE {lead['High95_RMSE']:.2f} | NSE {lead['NSE']:.3f}, "
                  f"High95 NSE {lead['High95_NSE']:.3f} | {time.perf_counter()-started:.1f}s", flush=True)
            torch.save(model.state_dict(), OUT_DIR / f'{checkpoint_prefix}_events{count}_seed{seed}.pt')
            pd.DataFrame(records).to_csv(OUT_DIR / 'validation_by_seed.csv', index=False)
            print(f'{count} events, seed {seed}: validation {metric} {metrics[metric]:.4f}')
    df = pd.DataFrame(records)
    keys = ['Events', 'Pool_pct', 'Synthetic_windows', 'Added_pct_of_real']
    summaries = dict(
        Mean_High95_NSE=('High95_NSE', 'mean'), SD_High95_NSE=('High95_NSE', 'std'),
        Mean_High95_RMSE=('High95_RMSE', 'mean'), Mean_Overall_RMSE=('Overall_RMSE', 'mean'))
    if probabilistic:
        summaries.update(Mean_High95_CRPS=('High95_CRPS', 'mean'), SD_High95_CRPS=('High95_CRPS', 'std'),
                         Mean_Overall_CRPS=('Overall_CRPS', 'mean'))
    ranking = df.groupby(keys, as_index=False).agg(**summaries)
    if probabilistic:
        base_crps = ranking.loc[ranking.Events == 0, 'Mean_High95_CRPS'].item()
        ranking['CRPS_reduction_vs_baseline'] = base_crps - ranking.Mean_High95_CRPS
    base = ranking.loc[ranking.Events == 0, 'Mean_High95_NSE'].item()
    ranking['NSE_gain_vs_baseline'] = ranking.Mean_High95_NSE - base
    ranking = ranking.sort_values(['Mean_' + metric, 'Events'], ascending=[probabilistic, True])
    ranking.to_csv(OUT_DIR / 'validation_ranking.csv', index=False)
    winner = int(ranking.iloc[0].Events)
    print('Validation ranking, best first:\n', ranking.to_string(index=False), flush=True)

    test_rows = []
    for count in sorted({0, winner}):
        for seed in SEEDS:
            model = HydroTransformer(mode=MODEL_MODE, taus=TAUS, d_model=64, nhead=4, num_layers=2).to(DEVICE)
            model.load_state_dict(torch.load(OUT_DIR / f'{checkpoint_prefix}_events{count}_seed{seed}.pt',
                                             map_location=DEVICE, weights_only=True))
            test_rows.append(dict(Events=count, Seed=seed, **score(model, cached, 'te')))
    pd.DataFrame(test_rows).to_csv(OUT_DIR / 'test_baseline_and_selected.csv', index=False)
    by_seed = pd.DataFrame(test_metrics)
    lead_keys = ['Mode', 'Syn_Ratio', 'Syn_Pct', 'Lead_Hour']
    df_all, df_all_std = aggregate_over_seeds(by_seed, lead_keys)
    df_peaks, df_peaks_std = aggregate_over_seeds(pd.DataFrame(peak_rows), ['Mode', 'Syn_Ratio', 'Syn_Pct'])
    df_det, df_prob = df_all[df_all.Mode == 'deterministic'], df_all[df_all.Mode == 'probabilistic']
    sd_det, sd_prob = df_all_std[df_all_std.Mode == 'deterministic'], df_all_std[df_all_std.Mode == 'probabilistic']
    df_pooled = df_all[df_all.Lead_Hour == 'ALL_12_LEADS'].copy()
    df_leads = df_all[df_all.Lead_Hour != 'ALL_12_LEADS'].copy()

    print_metric_tables(df_leads, df_pooled, df_peaks, high_thr)
    print_seed_summary(df_all, df_all_std)
    improvement = augmentation_improvement_table(df_all)
    print('\n=== RELATIVE PERFORMANCE CHANGE VS REAL-ONLY BASELINE (+12h, mean over seeds) ===', flush=True)
    print(improvement[['Mode', 'Syn_Pct', 'RMSE_Improvement_Pct', 'High95_RMSE_Improvement_Pct',
                       'NSE_Gain', 'High95_NSE_Gain']].round(3).to_string(index=False), flush=True)

    files = {
        'sweep_deterministic_all_leads.csv': df_det, 'sweep_probabilistic_all_leads.csv': df_prob,
        'sweep_deterministic_all_leads_std.csv': sd_det, 'sweep_probabilistic_all_leads_std.csv': sd_prob,
        'forecast_metrics_by_seed.csv': by_seed,
        'forecast_metrics_all_leads.csv': df_leads, 'forecast_metrics_pooled_12h.csv': df_pooled,
        'peak_window_metrics.csv': df_peaks, 'peak_window_metrics_std.csv': df_peaks_std,
        'augmentation_improvement_12h.csv': improvement, 'training_history.csv': pd.DataFrame(histories),
    }
    for filename, frame in files.items():
        if frame.empty:
            continue
        frame.to_csv(OUT_DIR / filename, index=False)
        print(f'[Saved] {OUT_DIR / filename}', flush=True)



def configure():
    global INPUT_CSV, SYN_NPZ, EVENTS_NPZ, OUT_DIR, P_COL, Q_COL, MODEL_MODE
    global DEVICE, USE_CUDA, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, EPOCHS, SEEDS, POOL_PERCENTAGES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hourly_csv', type=Path, default=INPUT_CSV)
    parser.add_argument('--synthetic_npz', type=Path, default=SYN_NPZ)
    parser.add_argument('--events_npz', type=Path, default=EVENTS_NPZ)
    parser.add_argument('--output_dir', type=Path, default=OUT_DIR)
    parser.add_argument('--p_col', default=P_COL)
    parser.add_argument('--q_col', default=Q_COL)
    parser.add_argument('--mode', choices=['deterministic', 'probabilistic'], default=MODEL_MODE)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--pool_percentages', nargs='+', type=int, default=list(POOL_PERCENTAGES))
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or 0 not in args.pool_percentages or any(not 0 <= x <= 100 for x in args.pool_percentages):
        parser.error('Use positive epochs, unique seeds and pool percentages 0â€“100 including baseline 0.')
    INPUT_CSV, SYN_NPZ, EVENTS_NPZ, OUT_DIR = args.hourly_csv, args.synthetic_npz, args.events_npz, args.output_dir
    P_COL, Q_COL, MODEL_MODE = args.p_col, args.q_col, args.mode
    EPOCHS, SEEDS, POOL_PERCENTAGES = args.epochs, tuple(args.seeds), tuple(args.pool_percentages)
    USE_CUDA = torch.cuda.is_available() if args.device == 'auto' else args.device == 'cuda'
    if USE_CUDA and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable.')
    DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
    TRAIN_BATCH_SIZE = EVAL_BATCH_SIZE = 256 if USE_CUDA else 64
    for path in (INPUT_CSV, SYN_NPZ, EVENTS_NPZ):
        if not path.is_file():
            parser.error(f'Missing input: {path}. See data/README.md.')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device=str(DEVICE), train_batch_size=TRAIN_BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
                  pool_seed=POOL_SEED, lookback=LOOKBACK, horizon=HORIZON, real_stride=REAL_TRAIN_STRIDE,
                  synthetic_stride=SYN_STRIDE, learning_rate=LR, patience=PATIENCE,
                  torch_version=str(torch.__version__), numpy_version=np.__version__, pandas_version=pd.__version__)
    config['input_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (INPUT_CSV, SYN_NPZ, EVENTS_NPZ)}
    (OUT_DIR / 'run_config.json').write_text(json.dumps(config, indent=2))


if __name__ == '__main__':
    configure()
    main()
