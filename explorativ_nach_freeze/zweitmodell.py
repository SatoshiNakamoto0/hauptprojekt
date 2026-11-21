"""Explorative replication with a second model (new LLM runs, after the freeze).

Runs the main-run prompts of SimKredit P, SimKredit K and Adult for the first N contexts (default 10) under S+ and
S0 with a different MLX model: 60 runs by default, run world by world in the order given by --welten. Prompt, system prompt, per-call seeds, sampling parameters,
parser, target of 500 valid rows and run loop are the project's own (generierung.py), unchanged; only the model
differs. Frozen files are not touched: everything goes to explorativ_nach_freeze/zweitmodell/<name>/.

On the Mac, in the project folder, with the venv active:
  1. Download (once, about 4.5 GB; writes the Hugging Face commit to REVISION):
       python explorativ_nach_freeze/zweitmodell.py --hole mlx-community/Llama-3.1-8B-Instruct-4bit \
              --modell models/llama-3.1-8b-instruct-4bit
  2. Quick check, one call per arm on context 0 of each given world (a few minutes, writes selbsttest_<time>.jsonl):
       python explorativ_nach_freeze/zweitmodell.py --modell models/llama-3.1-8b-instruct-4bit --name llama31_8b \
              --welten simkredit_p,simkredit_k --test
  3. Run (about 12 h; Ctrl-C interrupts, the same command resumes; keep the Mac plugged in, lid open):
       caffeinate -i python explorativ_nach_freeze/zweitmodell.py --modell models/llama-3.1-8b-instruct-4bit --name llama31_8b
  4. Evaluation:
       python explorativ_nach_freeze/zweitmodell_auswertung.py llama31_8b
Without a language model (stand-in model of the project, for tests): add --probelauf [--verzerrung 0.6].
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import generierung as G  # noqa: E402
from run import lade_config  # noqa: E402

STANDARD_WELTEN = ["simkredit_p", "simkredit_k", "adult"]
STOPP = ["<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|eom_id|>"]


class ZweitModell(G.Qwen):
    """generierung.Qwen for any MLX chat model. Differences: extra stop tokens are added only if they exist in
    the tokenizer's vocabulary (Qwen's '<|endoftext|>' is unknown to Llama 3, and an unknown string must not
    become the unknown token); the folder name is logged as revision when no REVISION file exists.
    Chat template, prompt cache, seeding and sampling are inherited unchanged."""

    def __init__(self, cfg: dict, ordner: Path):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        m = cfg["modell"]
        if not ordner.exists():
            raise FileNotFoundError(f"Modell fehlt: {ordner} (erst mit --hole herunterladen)")
        self.mx, self.stream_generate = mx, stream_generate
        self.model, self.tok = load(str(ordner))
        hf = getattr(self.tok, "_tokenizer", self.tok)
        vocab = hf.get_vocab()
        self.stopp = []
        for t in STOPP:
            if t in vocab:
                self.tok.add_eos_token(t)
                self.stopp.append(t)
        wunsch = {"temp": m["temperature"], "top_p": m["top_p"], "top_k": m["top_k"], "min_p": 0.0}
        erlaubt = inspect.signature(make_sampler).parameters
        self.sampler = make_sampler(**{k: v for k, v in wunsch.items() if k in erlaubt})
        self.nicht_unterstuetzt = sorted(set(wunsch) - set(erlaubt))
        self.max_tokens = int(m["max_tokens"])
        rev = ordner / "REVISION"
        self.revision = rev.read_text().strip() if rev.exists() else ordner.name
        self.ordner, self.ids, self.cache = ordner, [], None


def hole(repo: str, ziel: Path) -> None:
    """Download an MLX model and record the exact Hugging Face commit in REVISION."""
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(repo).sha
    snapshot_download(repo, revision=sha, local_dir=str(ziel))
    (ziel / "REVISION").write_text(f"{repo}@{sha}\n")
    print(f"geladen: {repo}@{sha} -> {ziel}")


def meta(cfg: dict, modell, name: str, welten: list[str], kontexte: int) -> dict:
    vers = {}
    for p in ("mlx", "mlx_lm", "numpy", "pandas"):
        try:
            vers[p] = __import__(p).__version__
        except Exception:
            vers[p] = None
    m = cfg["modell"]
    return {"name": name, "modell_revision": modell.revision, "stopp_tokens": getattr(modell, "stopp", None),
            "sampling": {k: m[k] for k in ("temperature", "top_p", "top_k", "max_tokens")},
            "nicht_unterstuetzt": getattr(modell, "nicht_unterstuetzt", None), "welten": welten,
            "kontexte": kontexte, "n_synth": cfg["studie"]["n_synth"], "max_aufrufe": cfg["studie"]["max_aufrufe"],
            "start": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "maschine": platform.platform(), "pakete": vers}


def selbsttest(cfg: dict, modell, out: Path, welten: list[str]) -> bool:
    """One call per arm on context 0 of each world: valid rows, timing, determinism (same seed, same text).
    Each test writes its own file, so earlier tests stay on record."""
    ok = True
    datei = out / f"selbsttest_{datetime.now():%Y%m%d_%H%M}.jsonl"
    with open(datei, "w", encoding="utf-8") as log:
        for welt in welten:
            it = next(x for x in G.plan(cfg, "haupt") if x["welt"] == welt and x["kontext"] == 0)
            for arm in ("splus", "s0"):
                it = {**it, "arm": arm}
                schema, user = G.baue_prompt(cfg, welt, arm, G.beispiele(cfg, it))
                seed = G.aufruf_seeds(cfg, it)[0]
                n_prompt = modell.start(G.SYSTEM, user)
                t0 = time.time()
                text, n_tok = modell.erzeuge(seed)
                sek = time.time() - t0
                nochmal = modell.erzeuge(seed)[0]
                modell.ende()
                zeilen, st = schema.parse(text)
                gleich = text == nochmal
                ok &= st["zeilen"] > 0 and len(zeilen) / st["zeilen"] >= 0.5 and gleich
                print(f"{welt:12s} {arm:5s} prompt {n_prompt:5d} tok | {len(zeilen):2d}/{st['zeilen']:2d} gültig | "
                      f"{n_tok:4d} tok in {sek:5.1f} s | gleicher Seed = gleicher Text: {gleich} | Gründe: {dict(st['gruende'])}")
                print("   " + "\n   ".join(text.strip().splitlines()[:3]))
                log.write(json.dumps({"welt": welt, "arm": arm, "seed": seed, "prompt_tokens": n_prompt,
                                      "tokens": n_tok, "sekunden": round(sek, 2), "gueltig": len(zeilen),
                                      "zeilen": st["zeilen"], "deterministisch": gleich, "text": text},
                                     ensure_ascii=False) + "\n")
    print("SELBSTTEST " + ("BESTANDEN" if ok else f"NICHT BESTANDEN: bitte {datei.name} ansehen"))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", help="Ordner des MLX-Modells, relativ zum Projektordner")
    ap.add_argument("--name", default=None, help="Name des Ausgabeordners, z. B. llama31_8b")
    ap.add_argument("--welten", default=",".join(STANDARD_WELTEN))
    ap.add_argument("--kontexte", type=int, default=10)
    ap.add_argument("--hole", metavar="REPO", help="Modell von Hugging Face laden, z. B. mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--test", action="store_true", help="nur Selbsttest: ein Aufruf je Arm auf zwei Prompts")
    ap.add_argument("--probelauf", action="store_true", help="ohne Sprachmodell (Ersatzmodell des Projekts)")
    ap.add_argument("--verzerrung", type=float, default=0.0, help="nur mit --probelauf: Positivkontrolle")
    args = ap.parse_args(argv)
    cfg = lade_config(str(ROOT / "config.yaml"))
    welten = [w.strip() for w in args.welten.split(",") if w.strip()]
    unbekannt = set(welten) - set(cfg["studie"]["welten"])
    if unbekannt:
        ap.error(f"unbekannte Welten: {sorted(unbekannt)}")
    if args.hole:
        if not args.modell:
            ap.error("--hole braucht --modell (Zielordner)")
        hole(args.hole, (ROOT / args.modell).resolve())
        return 0
    if args.probelauf:
        modell = G.Ersatzmodell(verzerrung=args.verzerrung)
        name = args.name or ("probelauf" if args.verzerrung == 0 else f"probelauf_verzerrung_{args.verzerrung:g}")
    else:
        if not args.modell or not args.name:
            ap.error("--modell und --name sind nötig")
        modell, name = ZweitModell(cfg, (ROOT / args.modell).resolve()), args.name
        print(f"Modell {modell.revision} · Stopp-Tokens {modell.stopp}"
              + (f" · nicht unterstützt: {modell.nicht_unterstuetzt}" if modell.nicht_unterstuetzt else ""))
    out = HERE / "zweitmodell" / name
    out.mkdir(parents=True, exist_ok=True)
    if args.test:
        return 0 if selbsttest(cfg, modell, out, welten) else 1
    status = out / "status.csv"
    fertig = set(pd.read_csv(status)["lauf"]) if status.exists() else set()
    if not (out / "meta.json").exists():
        (out / "meta.json").write_text(json.dumps(meta(cfg, modell, name, welten, args.kontexte), indent=2, ensure_ascii=False))
    plan = [it for it in G.plan(cfg, "haupt") if it["welt"] in welten and it["kontext"] < args.kontexte]
    plan.sort(key=lambda it: welten.index(it["welt"]))  # worlds in the given order; within a world as planned
    offen = [it for it in plan if it["lauf"] not in fertig]
    print(f"{name}: {len(plan)} Läufe, {len(plan) - len(offen)} fertig, {len(offen)} offen")
    t0 = time.time()
    for k, it in enumerate(offen, 1):
        schema, user = G.baue_prompt(cfg, it["welt"], it["arm"], G.beispiele(cfg, it))
        erg = G.lauf(modell, schema, user, G.aufruf_seeds(cfg, it), cfg["studie"]["n_synth"], out / f"{it['lauf']}.csv")
        zeile = {**{x: it[x] for x in ("lauf", "welt", "kontext", "n", "arm")}, **erg,
                 "modell": modell.revision, "zeit": datetime.now().isoformat(timespec="seconds")}
        pd.DataFrame([zeile]).to_csv(status, mode="a", header=not status.exists(), index=False)
        rest = (time.time() - t0) / k * (len(offen) - k) / 3600
        print(f"[{k:3d}/{len(offen)}] {it['lauf']:28s} {erg['status']:7s} {erg['gueltige_zeilen']:3d} Zeilen · "
              f"{erg['aufrufe']:2d} Aufrufe · Gültigkeit {erg['gueltig_quote']:.2f} · {erg['minuten']:.1f} min · "
              f"Rest ≈ {rest:.1f} h", flush=True)
        if k == 1 and erg["gueltig_quote"] < 0.5 and not args.probelauf:
            print("ABBRUCH: Weniger als die Hälfte der Zeilen ist gültig. Bitte die .jsonl-Datei des Laufs ansehen.")
            return 1
    print("FERTIG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
