"""Independent recomputation of TSTR results from the raw generated rows (main run).

Usage: python3 -I recompute.py <project_dir> <out_csv> [worlds...]
Writes one row per (world, context, condition) with standard and post-hoc class-balanced AUROCs.
"""
import sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
B, OUT = sys.argv[1], sys.argv[2]
WORLDS = sys.argv[3:] or ["adult", "osi", "simkredit_p", "simkredit_k"]

SPEC = {
    "adult": [("age", "int", 0), ("workclass", "cat", 0), ("education", "cat", 0), ("marital-status", "cat", 0),
              ("occupation", "cat", 0), ("race", "cat", 0), ("sex", "cat", 0), ("hours-per-week", "int", 0)],
    "osi": [("Administrative", "int", 0), ("ProductRelated", "int", 0), ("ProductRelated_Duration", "int", 0),
            ("BounceRates", "float", 3), ("ExitRates", "float", 3), ("PageValues", "float", 1),
            ("Month", "cat", 0), ("VisitorType", "cat", 0)],
    "simkredit": [("age", "int", 0), ("employment_status", "cat", 0), ("monthly_income_eur", "int", 0),
                  ("housing", "cat", 0), ("debt_to_income_pct", "int", 0), ("savings_rate_pct", "int", 0),
                  ("missed_payments_24m", "int", 0), ("loans_repaid_on_time", "int", 0)],
}
Q = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])


def fam(w):
    return "simkredit" if w.startswith("simkredit") else w


def runde(x, st=0):
    m = 10.0 ** st
    return np.floor(np.asarray(x, dtype=float) * m + 0.5) / m + 0.0


def read(path, spec, **kw):
    return pd.read_csv(path, dtype={n: str for n, t, _ in spec if t == "cat"}, keep_default_na=False, **kw)


def nb_sample(train, spec, m, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(m) < train["target"].mean()).astype(int)
    out = {n: np.empty(m, dtype=object) for n, _, _ in spec}
    for k in (0, 1):
        idx = np.where(y == k)[0]
        part = train[train["target"] == k] if (train["target"] == k).any() else train
        for n, t, _ in spec:
            if t == "cat":
                cats = sorted(train[n].astype(str).unique())
                w = np.array([(part[n].astype(str) == c).sum() for c in cats], float) + 1
                out[n][idx] = rng.choice(np.array(cats, dtype=object), len(idx), p=w / w.sum())
            else:
                q = np.quantile(part[n].to_numpy(float), Q)
                j = rng.choice(6, len(idx), p=np.diff(Q))
                out[n][idx] = rng.uniform(q[j], q[j + 1])
    df = pd.DataFrame({n: out[n] if t == "cat" else runde(out[n].astype(float), s).astype(int if t == "int" else float)
                       for n, t, s in spec})
    df["target"] = y
    return df


def tstr(train, test, spec, balanced=False):
    y = train["target"].to_numpy(int)
    if len(train) == 0 or len(np.unique(y)) < 2:
        return 0.5, 0.5
    num = [n for n, t, _ in spec if t != "cat"]
    cat = [n for n, t, _ in spec if t == "cat"]
    cw = "balanced" if balanced else None
    prep = lambda s: ColumnTransformer([("num", StandardScaler() if s else "passthrough", num),
                                        ("kat", OneHotEncoder(handle_unknown="ignore"), cat)])
    lr = Pipeline([("v", prep(True)), ("m", LogisticRegression(C=1.0, max_iter=2000, class_weight=cw))])
    rf = Pipeline([("v", prep(False)), ("m", RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                                    random_state=0, n_jobs=-1, class_weight=cw))])
    X, Xt, yt = train[num + cat], test[num + cat], test["target"].to_numpy(int)
    res = []
    for mdl in (lr, rf):
        mdl.fit(X, y)
        res.append(float(roc_auc_score(yt, mdl.predict_proba(Xt)[:, 1])))
    return tuple(res)


def key(df, spec):
    cols = [n for n, _, _ in spec] + ["target"]
    return [tuple(f"{v:.6g}" if isinstance(v, float) else str(v) for v in z) for z in df[cols].itertuples(index=False)]


ctxs = pd.read_csv(f"{B}/daten/kontexte.csv")
rows = []
t0 = time.time()
for w in WORLDS:
    spec = SPEC[fam(w)]
    test = read(f"{B}/daten/{w}_holdout.csv", spec, index_col="row_id")
    pool = read(f"{B}/daten/{w}_pool.csv", spec, index_col="row_id")
    for i in range(20):
        ids = ctxs[(ctxs.phase == "haupt") & (ctxs.welt == w) & (ctxs.kontext == i)].sort_values("position")["row_id"]
        ctx = pool.loc[ids.to_numpy()]
        base = {"welt": w, "kontext": i}
        lr, rf = tstr(ctx, test, spec)
        blr, brf = tstr(ctx, test, spec, True)
        rows.append({**base, "bedingung": "real", "auroc_lr": lr, "auroc_rf": rf, "bal_lr": blr, "bal_rf": brf,
                     "praevalenz": ctx["target"].mean(), "n_pos": int(ctx["target"].sum())})
        nb = [nb_sample(ctx, spec, 500, 2101 + k) for k in range(10)]
        std = [tstr(d, test, spec) for d in nb]
        bal = [tstr(d, test, spec, True) for d in nb]
        rows.append({**base, "bedingung": "nb", "auroc_lr": np.mean([a for a, _ in std]),
                     "auroc_rf": np.mean([b for _, b in std]), "bal_lr": np.mean([a for a, _ in bal]),
                     "bal_rf": np.mean([b for _, b in bal]), "praevalenz": np.mean([d["target"].mean() for d in nb])})
        prompt_keys = set(key(ctx, spec))
        for arm in ("splus", "s0"):
            syn = read(f"{B}/laeufe/haupt/{w}/ctx{i:02d}_{arm}.csv", spec)
            lr, rf = tstr(syn, test, spec)
            blr, brf = tstr(syn, test, spec, True)
            cp = np.array([k in prompt_keys for k in key(syn, spec)], bool)
            rows.append({**base, "bedingung": arm, "auroc_lr": lr, "auroc_rf": rf, "bal_lr": blr, "bal_rf": brf,
                         "praevalenz": syn["target"].mean(), "n_pos": int(syn["target"].sum()), "n": len(syn),
                         "kopien": cp.mean(), "duplikate": syn.duplicated().mean()})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"{w} ctx{i:02d} done {time.time() - t0:.0f}s", flush=True)
print("FERTIG", flush=True)
