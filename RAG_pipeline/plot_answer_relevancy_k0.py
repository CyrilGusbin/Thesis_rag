#!/usr/bin/env python3
# Plot answer_relevancy pour k0 à partir des rapports RAGAS existants.

import os, re, glob, json, argparse
from typing import Optional, Tuple, Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RE_MODEL = re.compile(r"(?:^|[/\\])(general|medical)(?:[/\\]|$)", re.I)
RE_K     = re.compile(r"(?:^|[/\\])k([012])(?:[/\\]|$)", re.I)
RE_CONF  = re.compile(r"(T[0-9.]+_TP[0-9.]+_MT\d+_RP[0-9.]+_TH[01])", re.I)

def normpath(p: str) -> str:
    return os.path.normpath(p).replace("\\", "/")

def extract_cat_from_input(inp: str) -> Optional[Tuple[str, str]]:
    p = normpath(inp).lower()
    m = RE_MODEL.search(p); k = RE_K.search(p)
    if not m or not k: return None
    return (m.group(1).lower(), f"k{k.group(1)}")

def config_label_from_input(inp: str) -> str:
    p = normpath(inp)
    c = RE_CONF.search(p)
    parts = []
    m = RE_MODEL.search(p); k = RE_K.search(p)
    if m: parts.append(m.group(1).lower())
    if k: parts.append(f"k={k.group(1)}")
    if c: parts.append(c.group(1))
    if not parts:
        parts.append(os.path.basename(p))
    lab = " | ".join(parts)
    # raccourcir un peu
    return lab[-90:] if len(lab) > 90 else lab

def load_answer_rel_from_metrics(mcsv: str) -> Optional[np.ndarray]:
    if not os.path.exists(mcsv): return None
    try:
        df = pd.read_csv(mcsv)
    except Exception:
        df = pd.read_csv(mcsv, sep=";")
    cols = {c.lower(): c for c in df.columns}
    if "answer_relevancy" not in cols: 
        return None
    s = pd.to_numeric(df[cols["answer_relevancy"]], errors="coerce").dropna().to_numpy(dtype=float)
    return s if s.size else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragas-dir", required=True, help="Racine des rapports RAGAS (contient *.metrics.csv et *.meta.json)")
    ap.add_argument("--outdir", default="figs_k0_answer_relevancy")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # on parcourt tous les *.meta.json pour récupérer l'input → catégorie
    metas = glob.glob(os.path.join(args.ragas_dir, "**", "*.meta.json"), recursive=True)
    entries: List[Dict] = []

    for mpath in metas:
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        inp = meta.get("input") or ""
        cat = extract_cat_from_input(inp)
        if not cat: 
            continue
        model, k = cat
        if k != "k0":   # <<< ne garder que k0
            continue

        stem = mpath[:-10]  # .meta.json → enlever suffixe
        mcsv = stem + ".metrics.csv"
        vals = load_answer_rel_from_metrics(mcsv)
        if vals is None:
            continue

        lab = config_label_from_input(inp)
        entries.append({
            "model": model,
            "k": k,
            "label": lab,
            "n": len(vals),
            "mean_answer_relevancy": float(np.mean(vals)),
            "vals": vals,
            "metrics_csv": mcsv
        })

    if not entries:
        print("Aucun résultat k0 trouvé dans les rapports RAGAS.")
        return

    # Export CSV récapitulatif
    rec_rows = [{
        "model": e["model"],
        "k": e["k"],
        "label": e["label"],
        "n": e["n"],
        "mean_answer_relevancy": e["mean_answer_relevancy"],
        "metrics_csv": e["metrics_csv"],
    } for e in entries]
    rec_df = pd.DataFrame(rec_rows).sort_values(
        by=["model", "mean_answer_relevancy"], ascending=[True, False]
    )
    csv_out = os.path.join(args.outdir, "k0_answer_relevancy_summary.csv")
    rec_df.to_csv(csv_out, index=False, encoding="utf-8")
    print(f"[OK] {csv_out}")

    # Bar charts par modèle
    for model in ("general", "medical"):
        subset = [e for e in entries if e["model"] == model]
        if not subset:
            continue
        subset.sort(key=lambda x: x["mean_answer_relevancy"], reverse=True)
        labels = [e["label"] for e in subset]
        means  = [e["mean_answer_relevancy"] for e in subset]

        fig, ax = plt.subplots(figsize=(max(8, len(labels)*0.6), 4.8))
        ax.bar(range(len(labels)), means)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("answer_relevancy (mean)")
        ax.set_title(f"{model}/k0 — answer_relevancy (mean per config)")
        fig.tight_layout()
        out = os.path.join(args.outdir, f"{model}_k0__answer_relevancy_bars.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"[OK] {out}")

    # Boxplot comparatif general/k0 vs medical/k0
    data = []
    labels = []
    for model in ("general", "medical"):
        all_vals = np.concatenate([e["vals"] for e in entries if e["model"] == model], axis=0) \
                   if any(e["model"] == model for e in entries) else np.array([])
        if all_vals.size:
            data.append(all_vals)
            labels.append(f"{model}/k0")
    if data:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("answer_relevancy")
        ax.set_title("answer_relevancy — distribution par catégorie (k0)")
        fig.tight_layout()
        out = os.path.join(args.outdir, "k0__answer_relevancy_box.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"[OK] {out}")
    else:
        print("[WARN] Rien à tracer pour le boxplot k0.")

if __name__ == "__main__":
    main()