"""A11: association analyses of the paper on Somers' D(X|Y), the primary scale (explorative, after the freeze).

Somers' D(X|Y) = 2 * AUROC(feature X, binary target Y) - 1 (rank-biserial; ties count 1/2). Unlike Pearson r and
D(Y|X) it does not depend on the class balance, which the LLM arms shift strongly (S+ in K: 3.8 % positives).
No new LLM runs. Contexts are the units: per context the 10 draws of a baseline are averaged first (as in
a10_prior.py), then mean over contexts with a 95 % t-interval (analyse.gepaart / ki).

  1. Decomposition y = beta * x + pi over 7 associations x 2 worlds (SimKredit P and K), x = e * D(prompt),
     y = e * D(generated), e = everyday sign. S+ and S0: main run. Baselines: all 10 draws with the seeds of
     run_batch.py (NB 2101+k identical to the official draws, SMOTE 5101+k, copula 6101+k, copula per class 7101+k);
     draw 0 is checked against ergebnisse/samples/. a10_robust.py used draw 0 only.
  2. Strength ratio R per world: sum of e * D(generated) / sum of e * D(prompt) over the 7 features, per context;
     a feature without variation in a two-class data set counts as 0 (as b4_b5); runs with one class drop out.
  3. Model-free split of the project's Z on Somers' D: (Z_P + Z_K)/2 prior part, (Z_P - Z_K)/2 fidelity part.
  4. Positive control with the project's stand-in model, if its runs exist (20 contexts):
       python explorativ_nach_freeze/zweitmodell.py --probelauf --kontexte 20 --name pk20_v0 --welten simkredit_p,simkredit_k
       python explorativ_nach_freeze/zweitmodell.py --probelauf --verzerrung 0.6 --kontexte 20 --name pk20_v06 --welten simkredit_p,simkredit_k
  5. Second model (Sect. 5.5): Llama 3.1 8B against Qwen3-8B on the same 10 contexts (zweitmodell/llama31_8b).
  6. Fig. 3 (fig_ratio_somersD.pdf/.png, English, LNCS text width 12.2 cm).

Run from the project folder:  python explorativ_nach_freeze/a11_somersD.py     (about 1 min)
Outputs in explorativ_nach_freeze/ergebnisse/: a11_zerlegung(_je_kontext).csv, a11_verhaeltnisse.csv, a11_z.csv,
a11_positivkontrolle.csv, a11_zweitmodell.csv, fig_ratio_somersD.pdf/.png
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EX = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EX)
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

ITEMS = list(lib.ITEMS)
E = np.array([lib.ITEMS[k] for k in ITEMS], float)
W = ("simkredit_p", "simkredit_k")
DRAWS = 10
BASE = {"nb": (lib.nb_sample, lib.NB_SEED), "smote": (lib.smote_nc, 5101), "copula": (lib.gauss_copula, 6101),
        "copula_k": (lib.gauss_copula_class, 7101)}


def somers(df, zero_if_constant=False):
    y = df["target"].to_numpy(int)
    out = []
    for it in ITEMS:
        if "=" in it:
            sp, v = it.split("=", 1)
            x = df[sp].astype(str).isin(v.split("|")).to_numpy(float)
        else:
            x = df[it].to_numpy(float)
        if len(np.unique(y)) < 2:
            out.append(np.nan)
        elif x.std() == 0:
            out.append(0.0 if zero_if_constant else np.nan)
        else:
            out.append(2 * roc_auc_score(y, x) - 1)
    return np.array(out, float)


def fit(xp, xk, yp, yk):
    x, y = np.concatenate([E * xp, E * xk]), np.concatenate([E * yp, E * yk])
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 6 or not np.isfinite(yp).any() or not np.isfinite(yk).any():
        return np.nan, np.nan
    beta, pi = np.linalg.lstsq(np.column_stack([x[ok], np.ones(ok.sum())]), y[ok], rcond=None)[0]
    return float(beta), float(pi)


def ratio(x, y):
    return float(np.sum(E * y) / np.sum(E * x)) if np.isfinite(x).all() and np.isfinite(y).all() else np.nan


def est(v):
    v = np.asarray(v, float)
    w, se, df, n = gepaart(v)
    lo, hi = ki(w, se, df, 0.95)
    return {"wert": w, "lo": lo, "hi": hi, "n": n}


def main():
    world = {w: lib.load_world(w) for w in W}
    rows, rrows, zrows = [], [], []
    for i in range(20):
        ctx = {w: lib.context(w, i, world[w][2]) for w in W}
        x = {w: somers(ctx[w]) for w in W}
        xz = {w: somers(ctx[w], True) for w in W}
        runs = {(w, a): lib.load_run(w, i, a, world[w][0]) for w in W for a in ("splus", "s0")}
        for arm in ("splus", "s0"):
            b, p = fit(x["simkredit_p"], x["simkredit_k"], somers(runs[("simkredit_p", arm)]),
                       somers(runs[("simkredit_k", arm)]))
            rows.append({"generator": arm, "kontext": i, "beta": b, "pi": p, "ziehungen": 1})
            for w in W:
                rrows.append({"generator": arm, "welt": w, "kontext": i, "R": ratio(xz[w], somers(runs[(w, arm)], True))})
        dp = {w: somers(runs[(w, "splus")]) - somers(runs[(w, "s0")]) for w in W}
        zrows.append({"kontext": i, "Z_P": np.nanmean(E * dp["simkredit_p"]), "Z_K": np.nanmean(E * dp["simkredit_k"])})
        for name, (gen, seed) in BASE.items():
            fits, rr = [], {w: [] for w in W}
            for k in range(DRAWS):
                d = {w: gen(ctx[w], world[w][0], lib.N_SYNTH, seed + k) for w in W}
                if k == 0:
                    for w in W:
                        saved = lib.read(f"{lib.OUT}/samples/{w}_{i:02d}_{name}.csv", world[w][0])
                        assert np.allclose(somers(saved), somers(d[w]), equal_nan=True), (name, w, i)
                fits.append(fit(x["simkredit_p"], x["simkredit_k"], somers(d["simkredit_p"]), somers(d["simkredit_k"])))
                for w in W:
                    rr[w].append(ratio(xz[w], somers(d[w], True)))
            fits = np.array(fits, float)
            rows.append({"generator": name, "kontext": i, "beta": np.nanmean(fits[:, 0]), "pi": np.nanmean(fits[:, 1]),
                         "ziehungen": DRAWS})
            for w in W:
                rrows.append({"generator": name, "welt": w, "kontext": i, "R": np.nanmean(rr[w])})
    d = pd.DataFrame(rows)
    d.to_csv(f"{lib.OUT}/a11_zerlegung_je_kontext.csv", index=False)
    zer = pd.DataFrame([{"generator": g, **{f"{c}_{k}": v for c in ("beta", "pi") for k, v in est(gg[c]).items()}}
                        for g, gg in d.groupby("generator", sort=False)])
    zer.to_csv(f"{lib.OUT}/a11_zerlegung.csv", index=False)
    r = pd.DataFrame(rrows)
    ver = pd.DataFrame([{"generator": g, "welt": w, **est(gg.R)} for (g, w), gg in r.groupby(["generator", "welt"], sort=False)])
    ver.to_csv(f"{lib.OUT}/a11_verhaeltnisse.csv", index=False)
    z = pd.DataFrame(zrows).dropna()
    zz = pd.DataFrame([{"groesse": k, **est(v)} for k, v in (("Z_P", z.Z_P), ("Z_K", z.Z_K),
                       ("(Z_P + Z_K)/2 Prior-Anteil", (z.Z_P + z.Z_K) / 2),
                       ("(Z_P - Z_K)/2 Treue-Anteil", (z.Z_P - z.Z_K) / 2))])
    zz.to_csv(f"{lib.OUT}/a11_z.csv", index=False)
    pk = positive_control(world)
    zm = second_model(world)
    pd.set_option("display.width", 200)
    for title, t in (("Zerlegung (Somers' D)", zer), ("Staerkeverhaeltnis R (Somers' D)", ver), ("Z-Aufteilung", zz),
                     ("Positivkontrolle", pk), ("Zweitmodell, 10 Kontexte", zm)):
        print(f"\n{title}\n{t.round(4).to_string(index=False) if t is not None else 'Laeufe fehlen, siehe Kopf'}")
    figure(ver)


def positive_control(world):
    names = {"pk20_v0": "ohne Prior", "pk20_v06": "Alltagsregel unter S+ (verzerrung 0.6)"}
    if not all(os.path.isdir(f"{EX}/zweitmodell/{n}") for n in names):
        return None
    out = []
    for n, lab in names.items():
        for arm in ("splus", "s0"):
            v = []
            for i in range(20):
                ctx = {w: somers(lib.context(w, i, world[w][2])) for w in W}
                g = {w: somers(lib.read(f"{EX}/zweitmodell/{n}/{w}/ctx{i:02d}_{arm}.csv", world[w][0])) for w in W}
                v.append(fit(ctx["simkredit_p"], ctx["simkredit_k"], g["simkredit_p"], g["simkredit_k"]))
            v = np.array(v, float)
            out.append({"lauf": lab, "arm": arm, **{f"pi_{k}": x for k, x in est(v[:, 1]).items()},
                        "beta": np.nanmean(v[:, 0])})
    pk = pd.DataFrame(out)
    pk.to_csv(f"{lib.OUT}/a11_positivkontrolle.csv", index=False)
    return pk


def second_model(world):
    folder = f"{EX}/zweitmodell/llama31_8b"
    if not os.path.isdir(folder):
        return None
    f = {}
    for i in range(10):
        x = {w: somers(lib.context(w, i, world[w][2])) for w in W}
        for src in ("qwen", "llama"):
            for arm in ("splus", "s0"):
                g = {w: lib.load_run(w, i, arm, world[w][0]) if src == "qwen" else
                     lib.read(f"{folder}/{w}/ctx{i:02d}_{arm}.csv", world[w][0]) for w in W}
                f[(src, arm, i)] = fit(x["simkredit_p"], x["simkredit_k"], somers(g["simkredit_p"]), somers(g["simkredit_k"]))
    out = []
    for lab, fn in (("Qwen S+", lambda i, j: f[("qwen", "splus", i)][j]), ("Qwen S0", lambda i, j: f[("qwen", "s0", i)][j]),
                    ("Llama S+", lambda i, j: f[("llama", "splus", i)][j]), ("Llama S0", lambda i, j: f[("llama", "s0", i)][j]),
                    ("Llama S+ - S0", lambda i, j: f[("llama", "splus", i)][j] - f[("llama", "s0", i)][j]),
                    ("Qwen - Llama (S+)", lambda i, j: f[("qwen", "splus", i)][j] - f[("llama", "splus", i)][j]),
                    ("Qwen - Llama (S+ - S0)", lambda i, j: (f[("qwen", "splus", i)][j] - f[("qwen", "s0", i)][j])
                     - (f[("llama", "splus", i)][j] - f[("llama", "s0", i)][j]))):
        out.append({"groesse": lab, **{f"{c}_{k}": v for j, c in enumerate(("beta", "pi"))
                                       for k, v in est([fn(i, j) for i in range(10)]).items()}})
    zm = pd.DataFrame(out)
    zm.to_csv(f"{lib.OUT}/a11_zweitmodell.csv", index=False)
    return zm


def figure(ver):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ORANGE, BLUE, INK, MUTED, GRID, AXIS = "#eb6834", "#2a78d6", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.linewidth": 0.6})
    order = [("splus", "labels (S+)", ORANGE, "s"), ("s0", "codes (S0)", BLUE, "o"), ("nb", "NB sampler", MUTED, "D"),
             ("smote", "SMOTE", MUTED, "v"), ("copula_k", "class-wise copula", MUTED, "^"),
             ("copula", "unconditional copula", MUTED, "P")]
    fig, ax = plt.subplots(figsize=(12.2 / 2.54, 2.55))
    for yi, (key, lab, col, mk) in enumerate(order):
        for w, filled, dy in (("simkredit_p", True, -0.14), ("simkredit_k", False, 0.14)):
            q = ver[(ver.generator == key) & (ver.welt == w)].iloc[0]
            ax.plot([q.lo, q.hi], [yi + dy] * 2, color=col, lw=1.0, zorder=2)
            ax.plot([q.wert], [yi + dy], ls="none", marker=mk, ms=5.5, mfc=col if filled else "white", mec=col,
                    mew=1.2, zorder=3)
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0.0, color=AXIS, lw=0.6, zorder=1)
    ax.set_yticks(range(len(order)), [o[1] for o in order])
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xlim(-0.2, 2.05)
    ax.set_xlabel("strength ratio R = generated / prompt associations, Somers' D(X|Y) (mean, 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], ls="none", marker="o", mfc=INK, mec=INK, ms=5, label="plausible world P"),
         Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=5, label="counterfactual world C")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{lib.OUT}/fig_ratio_somersD.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
