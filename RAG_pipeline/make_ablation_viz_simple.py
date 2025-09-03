
import os, re, json, glob, argparse
from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sacrebleu
from rouge_score import rouge_scorer

# ---------- helpers ----------
_RE_MODEL = re.compile(r"(?:^|[/\\])(medical|general)(?:[/\\]|$)", re.IGNORECASE)
_RE_K     = re.compile(r"k([0-2])", re.IGNORECASE)
ROUGE = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
RAGAS_COLS = ["answer_relevancy", "faithfulness", "context_precision", "context_recall"]

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def detect_category(path: str) -> Tuple[str, str, str]:
    s = path.replace("\\", "/").lower()
    m = _RE_MODEL.search(s)
    k = _RE_K.search(s)
    model = m.group(1) if m else "unknown"
    kstr = f'k{(k.group(1) if k else "?")}'
    return f"{model}/{kstr}", model, kstr

# ---------- text metrics ----------
def bleu_score(ref: str, hyp: str) -> float:
    if not ref.strip() or not hyp.strip():
        return 0.0
    return sacrebleu.corpus_bleu([hyp], [[ref]]).score  # 0..100

def rougel_f(ref: str, hyp: str) -> float:
    if not ref.strip() or not hyp.strip():
        return 0.0
    return ROUGE.score(ref, hyp)['rougeL'].fmeasure * 100.0  # 0..100

def eval_jsonl(jsonl_path: str) -> Dict[str, float]:
    bleus, rls = [], []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            ref = (obj.get("ground_truth") or "").strip()
            hyp = (obj.get("answer") or "").strip()
            bleus.append(bleu_score(ref, hyp))
            rls.append(rougel_f(ref, hyp))
    if not bleus:
        return {"mean_bleu": np.nan, "mean_rougel": np.nan, "n": 0}
    return {"mean_bleu": float(np.mean(bleus)),
            "mean_rougel": float(np.mean(rls)),
            "n": len(bleus)}

# ---------- RAGAS readers ----------
def read_ragas_metrics(metrics_csv: str) -> Dict[str, float]:
    try:
        df = pd.read_csv(metrics_csv)
    except Exception:
        return {c: np.nan for c in RAGAS_COLS}
    out = {}
    for c in RAGAS_COLS:
        if c in df.columns:
            out[c] = float(pd.to_numeric(df[c], errors="coerce").mean())
        else:
            out[c] = np.nan
    return out

def ragas_entry_to_category(metrics_csv: str, meta_json: str) -> Tuple[str, str, str]:
    # meta["input"] contient le chemin du JSONL à l’origine → on récupère la catégorie dessus
    try:
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        inp = (meta.get("input") or "")
    except Exception:
        inp = ""
    if not inp:
        # fallback: essaye de deviner depuis le chemin du csv/meta
        return detect_category(metrics_csv)
    return detect_category(inp)

# ---------- plotting ----------
def bar_by_category(df: pd.DataFrame, value_col: str, outpath: str, title: str, ylabel: str):
    if df.empty: return
    g = df.groupby("category")[value_col].agg(["mean", "std", "count"]).reset_index()
    idx = np.arange(len(g))
    y = g["mean"].to_numpy(float)
    yerr = g["std"].fillna(0.0).to_numpy(float)
    labels = g["category"].tolist()
    fig, ax = plt.subplots(figsize=(max(9, len(labels)*1.2), 6))
    ax.bar(idx, y, yerr=yerr, capsize=4)
    ax.set_xticks(idx); ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def box_by_category(df: pd.DataFrame, value_col: str, outpath: str, title: str, ylabel: str):
    if df.empty: return
    cats = sorted(df["category"].unique().tolist())
    data = [df[df["category"]==c][value_col].dropna().to_numpy(float) for c in cats]
    fig, ax = plt.subplots(figsize=(max(9, len(cats)*1.2), 6))
    ax.boxplot(data, labels=cats, showmeans=True, meanprops=dict(marker="^", markersize=7))
    ax.set_ylabel(ylabel); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def grouped_bar_compare(emb_summaries: Dict[str, pd.DataFrame], value_col: str,
                        outpath: str, title: str, ylabel: str):
    if len(emb_summaries) < 2: return
    cats = sorted(set().union(*[set(df["category"]) for df in emb_summaries.values()]))
    embs = sorted(emb_summaries.keys())
    means = np.full((len(embs), len(cats)), np.nan, dtype=float)
    for i, emb in enumerate(embs):
        g = emb_summaries[emb].groupby("category")[value_col].mean()
        for j, c in enumerate(cats):
            if c in g.index: means[i, j] = g.loc[c]
    x = np.arange(len(cats)); w = 0.8 / max(1, len(embs))
    fig, ax = plt.subplots(figsize=(max(10, len(cats)*1.4), 6))
    for i, emb in enumerate(embs):
        ax.bar(x + (i - (len(embs)-1)/2)*w, means[i], width=w, label=emb)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=25, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", default="experiments/emb_ablation",
                    help="Racine qui contient quelque part des dossiers EMB-* (recherche récursive)")
    ap.add_argument("--outdir", default="figs_embed_ablation", help="Dossier de sortie")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    # Recherche récursive des dossiers EMB-*
    emb_dirs = sorted(glob.glob(os.path.join(args.exp_root, "**", "EMB-*"), recursive=True))
    if not emb_dirs:
        print(f"[WARN] No folders under {args.exp_root}/**/EMB-*")
        return

    # pour comparaisons inter-embeddings
    text_summaries: Dict[str, pd.DataFrame] = {}
    ragas_summaries: Dict[str, pd.DataFrame] = {}

    for emb_dir in emb_dirs:
        emb_tag = os.path.basename(emb_dir).replace("EMB-", "")
        out_emb = os.path.join(args.outdir, emb_tag); ensure_dir(out_emb)
        print(f"\n===== Embedding: {emb_tag} =====")

        # ---- TEXT METRICS (JSONL) ----
        rows_text = []
        jsonl_dir = os.path.join(emb_dir, "jsonl")
        for jp in sorted(glob.glob(os.path.join(jsonl_dir, "**", "*.jsonl"), recursive=True)):
            cat, model, kstr = detect_category(jp)
            m = eval_jsonl(jp)
            rows_text.append({
                "embedding": emb_tag, "jsonl_path": jp, "category": cat, "model": model, "k": kstr,
                "mean_bleu": m["mean_bleu"], "mean_rougel": m["mean_rougel"], "n": m["n"],
            })
        df_text = pd.DataFrame(rows_text).sort_values(["category","jsonl_path"]).reset_index(drop=True)
        if not df_text.empty:
            df_text.to_csv(os.path.join(out_emb, "summary_text_metrics.csv"), index=False, encoding="utf-8")
            bar_by_category(df_text, "mean_bleu",   os.path.join(out_emb, "bleu_bar.png"),
                            f"BLEU — per category ({emb_tag})", "BLEU")
            box_by_category(df_text, "mean_bleu",   os.path.join(out_emb, "bleu_box.png"),
                            f"BLEU — distribution (per-file means) — {emb_tag}", "BLEU")
            bar_by_category(df_text, "mean_rougel", os.path.join(out_emb, "rougel_bar.png"),
                            f"ROUGE-L — per category ({emb_tag})", "ROUGE-L")
            box_by_category(df_text, "mean_rougel", os.path.join(out_emb, "rougel_box.png"),
                            f"ROUGE-L — distribution (per-file means) — {emb_tag}", "ROUGE-L")
            text_summaries[emb_tag] = df_text
            print(f"[OK] TEXT metrics → {out_emb}")
        else:
            print("[INFO] No JSONL found for this embedding.")

        # ---- RAGAS METRICS ----
        rows_ragas = []
        ragas_dir = os.path.join(emb_dir, "ragas_reports")
        metrics_files = sorted(glob.glob(os.path.join(ragas_dir, "**", "*.metrics.csv"), recursive=True))
        for mcsv in metrics_files:
            meta = mcsv[:-12] + ".meta.json"  # same stem
            cat, model, kstr = ragas_entry_to_category(mcsv, meta)
            vals = read_ragas_metrics(mcsv)
            row = {"embedding": emb_tag, "metrics_csv": mcsv, "category": cat, "model": model, "k": kstr}
            row.update(vals)
            rows_ragas.append(row)

        df_ragas = pd.DataFrame(rows_ragas).sort_values(["category","metrics_csv"]).reset_index(drop=True)
        if not df_ragas.empty:
            df_ragas.to_csv(os.path.join(out_emb, "summary_ragas.csv"), index=False, encoding="utf-8")
            for col, label in [
                ("answer_relevancy","answer_relevancy"),
                ("faithfulness","faithfulness"),
                ("context_precision","context_precision"),
                ("context_recall","context_recall"),
            ]:
                bar_by_category(df_ragas, col, os.path.join(out_emb, f"ragas_{col}_bar.png"),
                                f"RAGAS {label} — per category ({emb_tag})", label)
                box_by_category(df_ragas, col, os.path.join(out_emb, f"ragas_{col}_box.png"),
                                f"RAGAS {label} — distribution (per-file means) — {emb_tag}", label)
            ragas_summaries[emb_tag] = df_ragas
            print(f"[OK] RAGAS metrics → {out_emb}")
        else:
            print("[INFO] No RAGAS metrics found for this embedding.")

    # ---- Cross-embedding comparisons ----
    if len(text_summaries) >= 2:
        grouped_bar_compare(text_summaries, "mean_bleu",
            os.path.join(args.outdir, "compare_embeddings__bleu_bar.png"),
            "BLEU — per category by embedding", "BLEU")
        grouped_bar_compare(text_summaries, "mean_rougel",
            os.path.join(args.outdir, "compare_embeddings__rougel_bar.png"),
            "ROUGE-L — per category by embedding", "ROUGE-L")
    if len(ragas_summaries) >= 2:
        for col, label in [
            ("answer_relevancy","answer_relevancy"),
            ("faithfulness","faithfulness"),
            ("context_precision","context_precision"),
            ("context_recall","context_recall"),
        ]:
            grouped_bar_compare(ragas_summaries, col,
                os.path.join(args.outdir, f"compare_embeddings__ragas_{col}_bar.png"),
                f"RAGAS {label} — per category by embedding", label)

    print("\n✅ Done.")

if __name__ == "__main__":
    main()

