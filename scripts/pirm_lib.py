"""Shared library for the contribution experiments (normal-behaviour models + residual monitoring).

Physics variants of the per-turbine MLP2 (7 inputs: v, rho, NWP direction sin/cos, shear, PBL, neighbour spread):
  NN      : data loss only
  PINN    : + the terms of the forecasting study (partial-load density PDE, rated density invariance, monotonicity, Betz)
            collocation restricted to the TRAINING wind support (as in the forecasting study)
  PINNext : same terms, collocation over the full operating envelope 3.75-20 m/s (label-free, beyond data)
            + rated-region flatness (pitch-regulated constant power), rated region always enabled
Regime thresholds are fixed from the U93 spec (rated 11.5 m/s): partial <= 10 m/s, rated >= 13 m/s (reference density).
"""
import math
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

CTX = ["ctx_sin", "ctx_cos", "ctx_shear", "ctx_pbl_km", "ctx_spread5"]
R, TAU, CUTIN, CUTOUT = 2000., .35, 3., 25.
AREA = math.pi * 46.5 ** 2; BETZ = 16 / 27
PARTIAL_UPPER, RATED_LOWER, V_LO, V_EXT_HI = 10.0, 13.0, 3.75, 20.0


class MLP2(nn.Module):
    def __init__(s, vm, vs):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        s.vm, s.vs = float(vm), float(max(vs, .5))

    def forward(s, v, rho, ctx):
        z = torch.cat([torch.stack([(v - s.vm) / s.vs, (rho - 1.225) / .15], -1), ctx], -1)
        return torch.sigmoid(s.net(z).squeeze(-1))


def gate_t(v): return torch.sigmoid((v - CUTIN) / TAU) * torch.sigmoid((CUTOUT - v) / TAU)


def collocation(n, hi, g, rated_on):
    rho = 1.0 + .4 * torch.rand(n, generator=g)
    kinds = ["all", "partial"] + (["rated"] if rated_on else [])
    sizes = [n // len(kinds)] * len(kinds); sizes[0] += n - sum(sizes)
    pieces, off = [], 0
    for kd, k in zip(kinds, sizes):
        f = (rho[off:off + k] / 1.225) ** (1 / 3); q = torch.rand(k, generator=g)
        low = torch.full_like(q, V_LO); high = torch.full_like(q, hi)
        if kd == "partial": high = torch.clamp(PARTIAL_UPPER / f, min=V_LO, max=hi)
        if kd == "rated": low = torch.clamp(RATED_LOWER / f, min=V_LO, max=hi)
        pieces.append(low + (high - low) * q); off += k
    return torch.cat(pieces), rho


RATED_LEVEL_VREF = 15.0   # hourly-mean power reaches nameplate rating well above the 11.5 m/s spec rated speed


def physics_terms(m, pool, g, n, hi, rated_on, flat, level=0., wts=None):
    v, rho = collocation(n, hi, g, rated_on)
    v = v.requires_grad_(True); rho = rho.requires_grad_(True)
    ctx = pool[torch.randint(len(pool), (n,), generator=g)]
    p = m(v, rho, ctx)
    dv, dr = torch.autograd.grad(p.sum(), (v, rho), create_graph=True)
    vref = v.detach() * (rho.detach() / 1.225) ** (1 / 3)
    part = vref <= PARTIAL_UPPER; rat = (vref >= RATED_LOWER) if rated_on else torch.zeros_like(part)
    mm = lambda x, mk: (x * mk.float()).sum() / mk.float().sum().clamp_min(1.)
    up = .5 * rho * AREA * v ** 3 * BETZ / (1000 * R)
    terms = {"density": mm((rho * dr - p) ** 2, part), "rated": mm((rho * dr) ** 2, rat),
             "mono": F.relu(-dv).mean() / .05, "betz": mm(F.relu(p - up) ** 2, v >= 6.),
             "flat": mm((dv / .05) ** 2, rat) if flat > 0 else p.sum() * 0,
             "level": mm((p - 1.0) ** 2, vref >= RATED_LEVEL_VREF) if level > 0 else p.sum() * 0}
    w = {"density": 1., "rated": 1., "mono": 1., "betz": .1, "flat": flat, "level": level}
    if wts: w.update(wts)      # ablation / single-term variants
    loss = sum(w[k] * terms[k] for k in w)
    return loss, terms


def physics_diagnostics(m, pool, seed=123, n=4096):
    """Same envelope for every model: 3.75-20 m/s, rho 1.0-1.4, rated region on."""
    g = torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        v, rho = collocation(n, V_EXT_HI, g, True)
        v = v.requires_grad_(True); rho = rho.requires_grad_(True)
        ctx = pool[torch.randint(len(pool), (n,), generator=g)]
        p = m(v, rho, ctx); dv, dr = torch.autograd.grad(p.sum(), (v, rho))
    vref = v.detach() * (rho.detach() / 1.225) ** (1 / 3)
    part = vref <= PARTIAL_UPPER; rat = vref >= RATED_LOWER
    return {"phys_density": float(((rho * dr - p) ** 2)[part].mean()), "phys_rated": float(((rho * dr) ** 2)[rat].mean()),
            "neg_slope_pct": float((dv < -1e-4).float().mean() * 100), "rated_slope_abs": float(dv[rat].abs().mean()),
            "betz_viol_pct": float((p > .5 * rho * AREA * v ** 3 * BETZ / (1000 * R) + 1e-3)[v >= 6.].float().mean() * 100)}


def tensors(d):
    return (torch.tensor(d.wind_speed_mps.to_numpy(np.float32)), torch.tensor(d.air_density_kgm3.to_numpy(np.float32)),
            torch.tensor(d[CTX].to_numpy(np.float32)), torch.tensor((d.power_kw / R).to_numpy(np.float32)))


def train_nbm(tr, va, variant, beta, seed, epochs=150, patience=20, batch=512, wd=1e-4, wts=None, anchor=None, anchor_w=1.):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 7)
    m = MLP2(tr.wind_speed_mps.mean(), tr.wind_speed_mps.std())
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    Xtr, Xva = tensors(tr), tensors(va)
    pool = torch.tensor(tr[CTX].to_numpy(np.float32))
    hi_data = float(min(np.quantile(tr.wind_speed_mps, .995), CUTOUT - .75))
    if variant == "PINN": hi, rated_on, flat = hi_data, hi_data > RATED_LOWER, 0.
    elif variant == "PINNext": hi, rated_on, flat = V_EXT_HI, True, .1
    elif variant == "PINNspec": hi, rated_on, flat = V_EXT_HI, True, 0.
    elif variant == "MONO": hi, rated_on, flat = V_EXT_HI, True, 0.; wts = {"density": 0., "rated": 0., "betz": 0.}
    else: hi = rated_on = flat = None
    level = 1. if variant == "PINNspec" else 0.
    best, bad, state, ep = 1e9, 0, None, 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(perm), batch):
            ix = perm[i:i + batch]; v, r, c, y = (x[ix] for x in Xtr)
            loss = (m(v, r, c) * gate_t(v) - y).abs().mean()
            if variant != "NN" and beta > 0:
                pl, _ = physics_terms(m, pool, g, 256, hi, rated_on, flat, level, wts); loss = loss + beta * pl
            if anchor is not None:   # soft anchor to the turbine's own IEC binned curve inside the observed range
                ax, ay, avmax = anchor; na = 256
                vr = V_LO + (avmax - V_LO) * torch.rand(na, generator=g); ra = 1.0 + .4 * torch.rand(na, generator=g)
                vv = vr / (ra / 1.225) ** (1 / 3); ca = pool[torch.randint(len(pool), (na,), generator=g)]
                tgt = torch.tensor(np.interp(vr.numpy(), ax, ay) / R, dtype=torch.float32)
                loss = loss + anchor_w * (m(vv, ra, ca) * gate_t(vv) - tgt).abs().mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step()
        m.eval()
        with torch.no_grad():
            v, r, c, y = Xva; val = float((m(v, r, c) * gate_t(v) - y).abs().mean())
        if val < best - 1e-5: best, bad, state = val, 0, {k: x.clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); m.eval()
    return m, dict(val_nmae=best * 100, epochs=ep + 1, **physics_diagnostics(m, pool))


def predict(m, d):
    """power (kW) and dP/dv (kW per m/s) incl. operating gate."""
    v, r, c, _ = tensors(d); v = v.requires_grad_(True)
    p = m(v, r, c) * gate_t(v) * R
    dv, = torch.autograd.grad(p.sum(), v)
    return p.detach().numpy(), dv.numpy()


def iec_anchor(tr):
    vr = tr.wind_speed_mps * (tr.air_density_kgm3 / 1.225) ** (1 / 3)
    s = tr.assign(vr=vr).groupby(np.floor(vr / .5)).power_kw.agg(["mean", "size"]); s = s[s["size"] >= 5]
    x = np.r_[0, (s.index.to_numpy() + .5) * .5]; y = np.r_[0, s["mean"].to_numpy()]
    return (x, y, float(x[-1])) if x[-1] > V_LO + .5 else None


def iec_curve_predict(tr, d):
    vr = lambda x: x.wind_speed_mps * (x.air_density_kgm3 / 1.225) ** (1 / 3)
    s = tr.assign(vr=vr(tr)).groupby(np.floor(vr(tr) / .5)).power_kw.agg(["mean", "size"]); s = s[s["size"] >= 5]
    x = np.r_[0, (s.index.to_numpy() + .5) * .5]; y = np.r_[0, s["mean"].to_numpy()]
    return np.clip(np.interp(vr(d), x, y), 0, R)


# monitoring helpers
EDGES = np.r_[3.5, np.arange(4.5, 15.0, 1.0), 25.0001]
LAM, K_CUSUM, TARGET_FAR, WIN_H, MERGE_GAP = .05, .5, 1.0, 14 * 24, 24


def grid(df, col, times):
    return df.pivot_table(index="datetime", columns="turbine_id", values=col).reindex(index=times, columns=range(1, 9)).to_numpy().T


def binned_scales(r, v, ok):
    b = np.clip(np.digitize(np.nan_to_num(v), EDGES) - 1, 0, len(EDGES) - 2)
    mu = np.zeros((8, len(EDGES) - 1)); sg = np.ones_like(mu)
    for j in range(len(EDGES) - 1):
        pool = r[ok & (b == j)]
        pm = np.median(pool) if len(pool) > 30 else 0.
        ps = 1.4826 * np.median(np.abs(pool - pm)) if len(pool) > 30 else np.nan
        for i in range(8):
            x = r[i][ok[i] & (b[i] == j)]
            if len(x) >= 30: mu[i, j] = np.median(x); sg[i, j] = 1.4826 * np.median(np.abs(x - mu[i, j]))
            else: mu[i, j], sg[i, j] = pm, ps
    sg = np.where(np.isfinite(sg), sg, np.nanmedian(sg))
    return mu, np.maximum(sg, 5.)


def z_binned(r, v, ok, mu, sg):
    b = np.clip(np.digitize(np.nan_to_num(v), EDGES) - 1, 0, len(EDGES) - 2)
    z = (r - np.take_along_axis(mu, b, 1)) / np.take_along_axis(sg, b, 1)
    return np.where(ok, np.clip(z, -10, 10), np.nan)


def fit_physics_scale(r, slope, ok):
    """sigma(v) = sqrt(a^2 + (b*dP/dv)^2) per turbine, robust (Laplace-likelihood) grid fit; location = median."""
    pars = []
    for i in range(8):
        x = r[i][ok[i]]; s = np.abs(slope[i][ok[i]])
        if len(x) < 50: pars.append(None); continue
        med = np.median(x); e = np.abs(x - med)
        best = None
        for a in np.geomspace(5, 200, 30):
            for b in np.geomspace(.02, 2., 40):
                sig = np.sqrt(a * a + (b * s) ** 2)
                nll = np.mean(np.log(sig) + e / sig)
                if best is None or nll < best[0]: best = (nll, a, b)
        pars.append((med, best[1], best[2]))
    good = [p for p in pars if p is not None]
    fb = tuple(np.median(np.array(good), 0)) if good else (0., 50., .5)
    return [p if p is not None else fb for p in pars]


def z_physics(r, slope, ok, pars):
    z = np.full(r.shape, np.nan)
    for i, (med, a, b) in enumerate(pars):
        lap = np.sqrt(a * a + (b * np.abs(slope[i])) ** 2)      # Laplace scale (mean absolute deviation)
        z[i] = (r[i] - med) / (1.4826 * np.log(2) * lap)        # -> same unit as 1.4826*MAD used by binned scales
    return np.where(ok, np.clip(z, -10, 10), np.nan)


def loo_median(z, min_peers=3):
    out = np.full_like(z, np.nan)
    for i in range(8):
        o = np.delete(z, i, 0); cnt = np.isfinite(o).sum(0)
        with np.errstate(all="ignore"): med = np.nanmedian(o, 0)
        out[i] = np.where(cnt >= min_peers, med, np.nan)
    return out


def accumulate(s, kind):
    if kind == "INST": return np.abs(np.nan_to_num(s))
    e = np.zeros(s.shape[0]); sp = np.zeros_like(e); sn = np.zeros_like(e); out = np.zeros_like(s)
    for t in range(s.shape[1]):
        x = s[:, t]; ok = np.isfinite(x); x0 = np.nan_to_num(x)
        if kind == "EWMA":
            e = np.where(ok, LAM * x0 + (1 - LAM) * e, e); out[:, t] = np.abs(e) / math.sqrt(LAM / (2 - LAM))
        else:
            sp = np.where(ok, np.maximum(0, sp + x0 - K_CUSUM), sp); sn = np.where(ok, np.maximum(0, sn - x0 - K_CUSUM), sn)
            out[:, t] = np.maximum(sp, sn)
    return out


def episodes(alarm):
    n = 0
    for a in alarm:
        idx = np.flatnonzero(a)
        if len(idx): n += 1 + int((np.diff(idx) > MERGE_GAP).sum())
    return n


def pick_threshold(stat, scorable):
    hours = scorable.sum()
    cands = np.unique(np.quantile(stat[scorable], np.linspace(.90, .99999, 300)))
    for h in cands:
        if episodes(stat > h) / hours * 1000 <= TARGET_FAR: return h
    return cands[-1]
