
import os
import re
import csv
import json
import argparse
import subprocess
from typing import Dict, Any, List, Tuple

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

# ---------- Regex pour extraire model/k depuis le chemin ----------
_RE_K = re.compile(r"(?:^|[/\\])k(\d+)(?:[/\\]|$)", re.I)
_RE_MODEL = re.compile(r"(?:^|[/\\])(medical|general)(?:[/\\]|$)", re.I)


def parse_meta_from_path(p: str) -> Tuple[str, int]:
    """Retourne (model_label, k) à partir du chemin."""
    m_k = _RE_K.search(p)
    m_m = _RE_MODEL.search(p)
    k = int(m_k.group(1)) if m_k else -1
    model = m_m.group(1).lower() if m_m else "unknown"
    return model, k


def find_runs(grid_root: str) -> List[str]:
    """
    Détecte les dossiers "runs" contenant soit:
      - un sous-dossier 'ragas_jsonl' avec des *.jsonl
      - un fichier 'scores_bleu_rouge.csv'
    On garde seulement les feuilles (pas leurs parents).
    """
    runs = []
    for dp, dn, fn in os.walk(grid_root):
        has_jsonl_dir = os.path.isdir(os.path.join(dp, "ragas_jsonl"))
        has_scores_csv = os.path.exists(os.path.join(dp, "scores_bleu_rouge.csv"))
        if has_jsonl_dir or has_scores_csv:
            runs.append(dp)

    # Garder les feuilles (si un parent aussi match)
    leaves = []
    run_set = set(runs)
    for r in runs:
        if not any((r != o and r in o) for o in run_set):
            leaves.append(r)
    return sorted(set(leaves))


def find_single_jsonl(run_dir: str) -> str:
    """Retourne le premier JSONL dans run_dir/ragas_jsonl, sinon ''."""
    jdir = os.path.join(run_dir, "ragas_jsonl")
    if not os.path.isdir(jdir):
        return ""
    cands = [os.path.join(jdir, f) for f in os.listdir(jdir) if f.lower().endswith(".jsonl")]
    return cands[0] if cands else ""


# ---------- Lecture des scores depuis CSV ----------
def read_scores_csv(path_csv: str) -> Tuple[float, float, int]:
    """
    Lit 'scores_bleu_rouge.csv' et retourne (avg_bleu, avg_rougeL, n).
    Délimiteur auto ; ou , et colonnes attendues 'BLEU' / 'ROUGE-L' (ou variantes).
    """
    if not os.path.exists(path_csv):
        return (np.nan, np.nan, 0)

    bleu_vals, rouge_vals = [], []
    with open(path_csv, "r", encoding="utf-8") as f:
        head = f.readline()
        delim = ";" if head.count(";") >= head.count(",") else ","
        f.seek(0)
        rdr = csv.DictReader(f, delimiter=delim)

        bleu_keys = ["BLEU", "bleu"]
        rouge_keys = ["ROUGE-L", "rouge_l", "rouge-L", "ROUGE_L"]

        for row in rdr:
            b = next((row[k] for k in bleu_keys if k in row), None)
            r = next((row[k] for k in rouge_keys if k in row), None)
            try:
                if b is not None and str(b).strip() != "":
                    bleu_vals.append(float(str(b).replace(",", ".")))
                if r is not None and str(r).strip() != "":
                    rouge_vals.append(float(str(r).replace(",", ".")))
            except Exception:
                continue

    n = min(len(bleu_vals), len(rouge_vals)) if bleu_vals and rouge_vals else max(len(bleu_vals), len(rouge_vals))
    avg_bleu = float(np.nanmean(bleu_vals)) if bleu_vals else np.nan
    avg_rouge = float(np.nanmean(rouge_vals)) if rouge_vals else np.nan
    return (avg_bleu, avg_rouge, n)


# ---------- Calcul des scores directement depuis JSONL ----------
def compute_from_jsonl(path_jsonl: str) -> Tuple[float, float, int]:
    """
    Calcule BLEU (sacrebleu) et ROUGE-L (f-mes) moyens à partir d'un JSONL
    contenant au moins 'answer' et 'ground_truth' (ou 'reference').
    Retourne (avg_bleu, avg_rougeL, n_pairs).
    """
    if not os.path.exists(path_jsonl):
        return (np.nan, np.nan, 0)

    hyps, refs = [], []
    with open(path_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue

            hyp = (obj.get("answer") or "").strip()
            ref = (obj.get("ground_truth") or obj.get("reference") or "").strip()
            if hyp and ref:
                hyps.append(hyp)
                refs.append(ref)

    if not hyps:
        return (np.nan, np.nan, 0)

    # ROUGE-L (moyenne sur les paires)
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_vals = []
    for r, h in zip(refs, hyps):
        try:
            rouge_vals.append(rs.score(r, h)["rougeL"].fmeasure * 100.0)
        except Exception:
            rouge_vals.append(np.nan)
    avg_rouge = float(np.nanmean(rouge_vals)) if rouge_vals else np.nan

    # BLEU corpus (plus stable)
    try:
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    except Exception:
        bleu = np.nan

    return (float(bleu), float(avg_rouge), len(hyps))


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-root", default="grid_outputs",
                    help="Racine à scanner (contient les runs).")
    ap.add_argument("--topk", type=int, default=10,
                    help="Top-K à conserver par bucket (model x k).")
    ap.add_argument("--csv-out", default="rouge_ranking_topk.csv",
                    help="Chemin du CSV de sortie.")
    ap.add_argument("--plan-out", default="ragas_plan_topk.txt",
                    help="Fichier texte listant les JSONL sélectionnés.")
    ap.add_argument("--eval-script", default=None,
                    help="Script Python à appeler pour RAGAS (facultatif).")
    ap.add_argument("--llm", default="Qwen/Qwen3-8B",
                    help="Arg --llm passé au script RAGAS si --eval-script est fourni.")
    ap.add_argument("--emb", default="NeuML/pubmedbert-base-embeddings",
                    help="Arg --emb passé au script RAGAS si --eval-script est fourni.")
    ap.add_argument("--ragas-outdir", default="ragas_reports",
                    help="Dossier de sortie pour RAGAS si --eval-script est fourni.")
    ap.add_argument("--only-buckets", default="",
                    help="Limiter le traitement à certains buckets (ex: 'general_k1' ou 'medical_k2,general_k1').")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    # ✅ argparse remplace '-' par '_'
    allowed: set = set()
    if args.only_buckets:
        for tok in args.only_buckets.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "_" in tok:
                mdl, kk = tok.split("_", 1)
                mdl = mdl.lower().strip()
                if kk.lower().startswith("k"):
                    try:
                        allowed.add((mdl, int(kk[1:])))
                    except ValueError:
                        pass

    runs = find_runs(args.grid_root)
    if args.debug:
        print(f"🔎 Détection des runs: {len(runs)} trouvés sous {args.grid_root}")

    rows: List[Dict[str, Any]] = []

    for rdir in runs:
        model_label, k = parse_meta_from_path(rdir)
        if model_label not in ("medical", "general") or k not in (0, 1, 2):
            continue
        if allowed and (model_label, k) not in allowed:
            continue

        scores_csv = os.path.join(rdir, "scores_bleu_rouge.csv")
        jpath = find_single_jsonl(rdir)

        if os.path.exists(scores_csv):
            bleu, rouge, n = read_scores_csv(scores_csv)
            src = "csv"
        else:
            bleu, rouge, n = compute_from_jsonl(jpath) if jpath else (np.nan, np.nan, 0)
            src = "jsonl"

        if np.isnan(rouge) or n == 0:
            if args.debug:
                print(f"  ⚠️  Skip (scores indisponibles) → {rdir}")
            continue

        rows.append({
            "model_label": model_label,
            "k": k,
            "run_dir": rdir,
            "jsonl_path": jpath,
            "avg_rougeL": rouge,
            "avg_bleu": bleu,
            "n": n,
            "source": src,
        })

    if not rows:
        print("Aucun run exploitable.")
        return

    # Regroupe par bucket
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for it in rows:
        key = f"{it['model_label']}_k{it['k']}"
        buckets.setdefault(key, []).append(it)

    # Tri dans chaque bucket (ROUGE-L puis BLEU)
    for key in buckets:
        buckets[key].sort(key=lambda x: (x["avg_rougeL"], x["avg_bleu"]), reverse=True)
        if args.debug:
            print(f"🧺 {key}: {len(buckets[key])} runs, conserve top-{args.topk}")

    # Ordre d’écriture des buckets
    default_order = ["medical_k0", "medical_k1", "medical_k2",
                     "general_k0", "general_k1", "general_k2"]
    if args.only_buckets:
        key_order = [b.strip() for b in args.only_buckets.split(",") if b.strip()]
    else:
        key_order = default_order

    # Écrit CSV + plan
    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
    with open(args.csv_out, "w", encoding="utf-8", newline="") as fcsv, \
         open(args.plan_out, "w", encoding="utf-8") as fplan:
        w = csv.writer(fcsv)
        w.writerow(["bucket", "rank", "model_label", "k",
                    "avg_rougeL", "avg_bleu", "n", "run_dir", "jsonl_path", "source"])
        for key in key_order:
            items = buckets.get(key, [])
            for rank, it in enumerate(items[:args.topk], 1):
                w.writerow([
                    key, rank, it["model_label"], it["k"],
                    f"{it['avg_rougeL']:.6f}",
                    f"{it['avg_bleu']:.6f}" if not np.isnan(it["avg_bleu"]) else "",
                    it["n"], it["run_dir"], it["jsonl_path"], it["source"]
                ])
                if it["jsonl_path"]:
                    fplan.write(it["jsonl_path"] + "\n")

    print(f"✅ CSV écrit → {os.path.abspath(args.csv_out)}")
    print(f"📝 Plan JSONL → {os.path.abspath(args.plan_out)}")

    # Optionnel: lancer RAGAS sur le plan
    if args.eval_script:
        print("▶️  Lancement RAGAS sur les JSONL sélectionnés…")
        with open(args.plan_out, "r", encoding="utf-8") as f:
            for line in f:
                inp = line.strip()
                if not inp:
                    continue
                cmd = [
                    "python", args.eval_script,
                    "--input", inp,
                    "--llm", args.llm,
                    "--emb", args.emb,
                    "--outdir", args.ragas_outdir
                ]
                if args.debug:
                    pretty = " ".join([f'"{c}"' if " " in c else c for c in cmd])
                    print("   ", pretty)
                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"RAGAS a échoué pour {inp}: {e}")


if __name__ == "__main__":
    main()



