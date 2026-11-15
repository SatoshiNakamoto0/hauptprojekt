"""Explorative post-hoc analyses after the freeze (no new LLM runs).

Shared helpers: loading data and runs, the project's TSTR protocol, additional baseline generators
(NB with a fixed positive count, SMOTE-NC, Gaussian copula), association values r and the SimKredit risk term.

The TSTR protocol and the NB sampler come from recompute_lib.py, which reproduces the official
messwerte.csv (LR exact, RF up to 0.0025 because of platform differences). The statistical estimators
(gepoolt, gepaart, schaetzer) are imported unchanged from the project's analyse.py.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
# project root: environment variable HAUPTPROJEKT, else the parent folder of this folder
B = os.environ.get("HAUPTPROJEKT", os.path.abspath(os.path.join(HERE, "..")))
OUT = os.path.join(HERE, "ergebnisse")
sys.path.insert(0, HERE)   # recompute_lib.py (verified re-implementation of the TSTR protocol)
sys.path.insert(1, B)      # project code: analyse.py, daten.py (unchanged)
from recompute_lib import SPEC, fam, key, nb_sample, read, runde, tstr  # noqa: E402,F401
from analyse import gepaart, gepoolt, ki, kategorie, schaetzer  # noqa: E402,F401

warnings.filterwarnings("ignore")

WORLDS = ["adult", "osi", "simkredit_p", "simkredit_k"]
PLAUSIBLE = ["adult", "osi", "simkredit_p"]
N_CTX = 20
N_SYNTH = 500
NB_SEED = 2101
ITEMS = {  # sign = everyday expectation (= world P), from config.yaml (zusammenhaenge.simkredit)
    "monthly_income_eur": -1, "debt_to_income_pct": 1, "savings_rate_pct": -1, "missed_payments_24m": 1,
    "loans_repaid_on_time": -1, "employment_status=unemployed": 1, "housing=owner": -1}

_CTX = None


def contexts_table() -> pd.DataFrame:
    global _CTX
    if _CTX is None:
        _CTX = pd.read_csv(f"{B}/daten/kontexte.csv")
    return _CTX


def load_world(w: str):
    spec = SPEC[fam(w)]
    test = read(f"{B}/daten/{w}_holdout.csv", spec, index_col="row_id")
    pool = read(f"{B}/daten/{w}_pool.csv", spec, index_col="row_id")
    return spec, test, pool


def context(w: str, i: int, pool: pd.DataFrame) -> pd.DataFrame:
    c = contexts_table()
    ids = c[(c.phase == "haupt") & (c.welt == w) & (c.kontext == i)].sort_values("position")["row_id"]
    return pool.loc[ids.to_numpy()]


def load_run(w: str, i: int, arm: str, spec) -> pd.DataFrame:
    return read(f"{B}/laeufe/haupt/{w}/ctx{i:02d}_{arm}.csv", spec)


def _frame(out: dict, spec, y) -> pd.DataFrame:
    df = pd.DataFrame({n: out[n] if t == "cat" else runde(np.asarray(out[n], float), s).astype(int if t == "int" else float)
                       for n, t, s in spec})
    df["target"] = np.asarray(y, int)
    return df


# ------------------------------------------------------------------------------------------ generators
Q = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])


def nb_fixed(train: pd.DataFrame, spec, m: int, n_pos: int, seed: int) -> pd.DataFrame:
    """Project NB sampler (identical per-class sampling), but with exactly n_pos positive rows."""
    rng = np.random.default_rng(seed)
    y = np.zeros(m, int)
    y[:n_pos] = 1
    rng.shuffle(y)
    out = {n: np.empty(m, dtype=object) for n, _, _ in spec}
    for k in (0, 1):
        idx = np.where(y == k)[0]
        if len(idx) == 0:
            continue
        part = train[train["target"] == k] if (train["target"] == k).any() else train
        for n, t, _ in spec:
            if t == "cat":
                cats = sorted(train[n].astype(str).unique())
                wts = np.array([(part[n].astype(str) == c).sum() for c in cats], float) + 1
                out[n][idx] = rng.choice(np.array(cats, dtype=object), len(idx), p=wts / wts.sum())
            else:
                q = np.quantile(part[n].to_numpy(float), Q)
                j = rng.choice(6, len(idx), p=np.diff(Q))
                out[n][idx] = rng.uniform(q[j], q[j + 1])
    return _frame(out, spec, y)


def smote_nc(train: pd.DataFrame, spec, m: int, seed: int, k: int = 5) -> pd.DataFrame:
    """SMOTE-NC as a generator (as in TabDDPM's SMOTE baseline, here for mixed data).
    Class labels are drawn like the project's NB sampler (Bernoulli with the prompt prevalence).
    Numeric: interpolation between a row and one of its k nearest same-class neighbours.
    Categorical: most frequent value among the k nearest neighbours (SMOTENC rule, ties at random).
    Distance: numeric features z-scaled on the training rows; one-hot categoricals scaled by
    median(class std of the scaled numerics) / 2, as in imbalanced-learn's SMOTENC."""
    rng = np.random.default_rng(seed)
    y = (rng.random(m) < train["target"].mean()).astype(int)
    num = [n for n, t, _ in spec if t != "cat"]
    cat = [n for n, t, _ in spec if t == "cat"]
    Xn = train[num].to_numpy(float)
    mu, sd = Xn.mean(0), Xn.std(0)
    sd[sd == 0] = 1.0
    out = {n: np.empty(m, dtype=object) for n, _, _ in spec}
    for c in (0, 1):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        part = train[train["target"] == c]
        if len(part) == 0:
            part = train
        pn = part[num].to_numpy(float)
        pc = part[cat].astype(str).to_numpy()
        nc = len(part)
        if nc == 1:
            src = np.zeros(len(idx), int)
            for j, n in enumerate(num):
                out[n][idx] = pn[src, j]
            for j, n in enumerate(cat):
                out[n][idx] = pc[src, j]
            continue
        z = (pn - mu) / sd
        med = float(np.median(z.std(0))) if len(num) else 1.0
        med = med if med > 0 else 1.0
        oh = np.concatenate([(pc[:, [j]] == np.unique(pc[:, j])[None, :]).astype(float) for j in range(len(cat))],
                            axis=1) * (med / 2) if cat else np.zeros((nc, 0))
        feat = np.concatenate([z, oh], axis=1)
        d = ((feat[:, None, :] - feat[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        kk = min(k, nc - 1)
        nn = np.argsort(d, axis=1, kind="stable")[:, :kk]
        i0 = rng.integers(0, nc, len(idx))
        j0 = nn[i0, rng.integers(0, kk, len(idx))]
        g = rng.random(len(idx))[:, None]
        newn = pn[i0] + g * (pn[j0] - pn[i0])
        for j, n in enumerate(num):
            out[n][idx] = newn[:, j]
        for j, n in enumerate(cat):
            vals = pc[nn[i0], j]  # (len(idx), kk)
            res = np.empty(len(idx), dtype=object)
            for r_ in range(len(idx)):
                u, cnt = np.unique(vals[r_], return_counts=True)
                best = u[cnt == cnt.max()]
                res[r_] = best[rng.integers(0, len(best))] if len(best) > 1 else best[0]
            out[n][idx] = res
    return _frame(out, spec, y)


def gauss_copula(train: pd.DataFrame, spec, m: int, seed: int) -> pd.DataFrame:
    """Gaussian copula over all columns including the target (unconditional, as SDV's GaussianCopula).
    Numeric marginals: empirical (normal scores from mid-ranks; sampling by linear interpolation of the
    empirical quantile function). Categorical and target: frequency-ordered intervals on [0, 1] with
    uniform jitter (as RDT's UniformEncoder). Correlation of the normal scores, repaired to be positive definite."""
    rng = np.random.default_rng(seed)
    cols = [(n, t) for n, t, _ in spec] + [("target", "cat")]
    n = len(train)
    Z = np.zeros((n, len(cols)))
    enc = []
    for j, (c, t) in enumerate(cols):
        if t == "cat":
            v = train[c].astype(str).to_numpy()
            vc = pd.Series(v).value_counts()
            cats = sorted(vc.index, key=lambda s: (-vc[s], s))
            p = np.array([vc[s] for s in cats], float) / n
            hi = np.cumsum(p)
            lo = hi - p
            pos = {s: i for i, s in enumerate(cats)}
            ii = np.array([pos[s] for s in v])
            u = lo[ii] + rng.random(n) * p[ii]
            enc.append(("cat", np.array(cats, dtype=object), hi))
        else:
            x = train[c].to_numpy(float)
            u = rankdata(x, method="average") / (n + 1)
            enc.append(("num", np.sort(x), None))
        Z[:, j] = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    sdz = Z.std(0)
    C = np.corrcoef(Z, rowvar=False)
    C[:, sdz == 0] = 0.0
    C[sdz == 0, :] = 0.0
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    C = (V * np.clip(w, 1e-6, None)) @ V.T
    dd = np.sqrt(np.diag(C))
    C = C / dd[:, None] / dd[None, :]
    zs = rng.multivariate_normal(np.zeros(len(cols)), C, size=m, method="cholesky")
    us = norm.cdf(zs)
    out = {}
    for j, ((c, t), (kind, a, hi)) in enumerate(zip(cols, enc)):
        if kind == "cat":
            k = np.searchsorted(hi, us[:, j], side="right")
            out[c] = a[np.minimum(k, len(a) - 1)]
        else:
            q = np.linspace(1 / (n + 1), n / (n + 1), n)  # plotting positions of the sorted sample
            out[c] = np.interp(us[:, j], q, a)
    y = out.pop("target").astype(int)
    return _frame(out, spec, y)


def gauss_copula_class(train: pd.DataFrame, spec, m: int, seed: int) -> pd.DataFrame:
    """Class-conditional variant: labels drawn like the NB sampler, one Gaussian copula per class
    (NB plus within-class dependence)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(m) < train["target"].mean()).astype(int)
    parts = []
    for c in (0, 1):
        mc = int((y == c).sum())
        if mc == 0:
            continue
        part = train[train["target"] == c]
        if len(part) == 0:
            part = train
        d = gauss_copula(part, spec, mc, int(rng.integers(0, 2**31 - 1)))
        d["target"] = c
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


# ------------------------------------------------------------------------------------------ associations
def r_values(df: pd.DataFrame, items) -> dict:
    """Same definition as bewertung.r_werte: correlation of feature / indicator 'col=a|b' with the target."""
    y = df["target"].to_numpy(float)
    out = {}
    for it in items:
        if "=" in it:
            sp, vals = it.split("=", 1)
            x = df[sp].astype(str).isin(vals.split("|")).to_numpy(float)
        else:
            x = df[it].to_numpy(float)
        out[f"r:{it}"] = float(np.corrcoef(x, y)[0, 1]) if len(df) > 2 and x.std() > 0 and y.std() > 0 else np.nan
    return out


# Risk term of the SimKredit generator (daten.simkredit_merkmale). z_inc is standardised log income;
# mean and sd of log_inc over the simulated 110 000 rows are computed once (simkredit_loginc_moments).
def risk_term(df: pd.DataFrame, m_log: float, s_log: float) -> np.ndarray:
    inc = np.clip(df["monthly_income_eur"].to_numpy(float), 10, None)
    z_inc = (np.log(inc) - m_log) / s_log
    debt = df["debt_to_income_pct"].to_numpy(float)
    sav = df["savings_rate_pct"].to_numpy(float)
    missed = df["missed_payments_24m"].to_numpy(float)
    ontime = df["loans_repaid_on_time"].to_numpy(float)
    emp = df["employment_status"].astype(str).to_numpy()
    hou = df["housing"].astype(str).to_numpy()
    return (0.045 * (debt - 17) - 0.04 * (sav - 17) + 0.55 * missed - 0.25 * ontime
            + 1.0 * (emp == "unemployed") + 0.5 * (emp == "temporary") - 0.4 * (hou == "owner")
            + 0.9 * (hou == "no_fixed_address") - 0.25 * z_inc + 0.6 * ((missed >= 2) & (debt > 30)))
