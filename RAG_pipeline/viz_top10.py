import os
import re
import glob
import json
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# ====== Constantes =======
# =========================

METRIC_COLS = ["answer_relevancy", "faithfulness", "context_precision", "context_recall"]

# regex pour extraire infos depuis le chemin des JSONL
_RE_MODEL = re.compile(r"(?:^|[/\\])(medical|general)(?:[/\\]|$)", re.IGNORECASE)
_RE_K     = re.compile(r"(?:^|[/\\])k([0-2])(?:[/\\]|$)", re.IGNORECASE)
_RE_CONF  = re.compile(r"(T[0-9.]+_TP[0-9.]+_MT\d+_RP[0-9.]+_TH[01])", re.IGNORECASE)

CATEGORIES = [
    ("general", "k0"),
    ("general", "k1"),
    ("general", "k2"),
    ("medical", "k0"),
    ("medical", "k1"),
    ("medical", "k2"),
]


# =========================
# ====== Utilitaires ======
# =========================

def normpath_lower(p: str) -> str:
    return os.path.normpath(p).replace("\\", "/").lower()

def ensure_dir(d: str):
    os.makedirs(d or ".", exist_ok=True)

def config_label_from_path(p: str) -> str:
    m = _RE_MODEL.search(p)
    k = _RE_K.search(p)
    c = _RE_CONF.search(p)
    bits = []
    if m: bits.append(m.group(1).lower())
    if k: bits.append(f'k={k.group(1)}')
    if c: bits.append(c.group(1))
    if not bits:
        bits.append(os.path.basename(os.path.dirname(p)))
    return " | ".join(bits)

def category_from_path(p: str) -> Optional[Tuple[str, str]]:
    m = _RE_MODEL.search(p)
    k = _RE_K.search(p)
    if not m or not k:
        return None
    return (m.group(1).lower(), f'k{k.group(1)}')

def parse_only_buckets_arg(arg: str) -> Optional[List[str]]:
    """
    Convertit 'general/k1,medical/k2' (ou avec underscores) en liste normalisée ['general/k1','medical/k2'].
    """
    if not arg:
        return None
    items = []
    for tok in arg.split(","):
        s = tok.strip().lower().replace("_", "/")
        if not s:
            continue
        # valider format simple
        if "/" in s:
            model, kval = s.split("/", 1)
            if model in ("general","medical") and kval in ("k0","k1","k2"):
                items.append(f"{model}/{kval}")
    return items or None


# ===============================
# ====== Chargement ranking =====
# ===============================

def load_ranking_csv(path: str, sort_col: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(path)
    # détecte colonne de tri si non fournie
    if sort_col is None:
        candidates = [c for c in df.columns if isinstance(c, str)]
        pref = [
            "rougeL_f", "rougeLsum_f", "rouge2_f", "rouge1_f",
            "meteor", "bleu", "bleu4", "score", "avg_rougeL"
        ]
        chosen = None
        for p in pref:
            if p in candidates:
                chosen = p
                break
        if chosen is None:
            # dernière colonne numérique
            num_cols = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
            chosen = num_cols[-1] if num_cols else None
        sort_col = chosen
    if sort_col is None:
        raise ValueError("Impossible de déterminer la colonne de tri (utilise --sort-col).")

    if sort_col not in df.columns:
        raise ValueError(f"Colonne de tri '{sort_col}' absente du ranking.")

    df = df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)
    return df, sort_col


# =============================================
# ====== Indexation des rapports RAGAS =========
# =============================================

def index_ragas_reports(ragas_dir: str, debug: bool=False) -> Dict[str, Dict[str, str]]:
    """
    Retourne un mapping:
      key = chemin 'input' normalisé (jsonl) tel qu'écrit dans *.meta.json
      value = { 'meta': path, 'summary': path_or_None, 'metrics': path_or_None, 'fails': path_or_None }
    """
    mapping: Dict[str, Dict[str, str]] = {}
    metas = glob.glob(os.path.join(ragas_dir, "**", "*.meta.json"), recursive=True)
    if debug:
        print(f"[DEBUG] {len(metas)} meta.json trouvés dans {ragas_dir}")

    for mpath in metas:
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
            in_path = normpath_lower(meta.get("input", ""))
            if not in_path:
                continue
            base = mpath[:-10]  # strip ".meta.json"
            entry = {
                "meta": mpath,
                "summary": base + ".summary.txt" if os.path.exists(base + ".summary.txt") else "",
                "metrics": base + ".metrics.csv" if os.path.exists(base + ".metrics.csv") else "",
                "fails": base + ".fails.txt" if os.path.exists(base + ".fails.txt") else "",
            }
            mapping[in_path] = entry
        except Exception as e:
            if debug:
                print(f"[WARN] Lecture meta ratée: {mpath} ({e})")
    return mapping


# =====================================================
# ====== Lookup robuste du *.metrics.csv <-> JSONL ====
# =====================================================

def find_metrics_csv_for_jsonl(jsonl_path: str, meta_index: Dict[str, Dict[str, str]]) -> Optional[str]:
    """
    Essaie d'abord un match exact (clé = meta['input']), puis un match par suffixe.
    Permet d'accorder chemins relatifs/absolus.
    """
    key = normpath_lower(jsonl_path)

    # 1) match exact
    entry = meta_index.get(key)
    if entry:
        m = entry.get("metrics", "")
        return m if m and os.path.exists(m) else None

    # 2) match par suffixe exact
    candidates = []
    for k_meta, v in meta_index.items():
        if k_meta.endswith(key):
            m = v.get("metrics", "")
            if m and os.path.exists(m):
                candidates.append((k_meta, m))

    # 3) essai suffixe à partir de "grid_outputs/"
    if not candidates and "grid_outputs/" in key:
        tail = key.split("grid_outputs/", 1)[1]
        for k_meta, v in meta_index.items():
            if k_meta.endswith(tail):
                m = v.get("metrics", "")
                if m and os.path.exists(m):
                    candidates.append((k_meta, m))

    # 4) si multiples, prendre le chemin meta le plus long (suffixe le plus spécifique)
    if candidates:
        candidates.sort(key=lambda km: len(km[0]), reverse=True)
        return candidates[0][1]

    return None


# ==========================================
# ====== Lecture métriques + Bootstrap =====
# ==========================================

def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, ci: float = 0.95, rng=None) -> Tuple[float, float, float]:
    """Retourne (mean, lo, hi). values peut contenir des NaN (ignorés)."""
    vals = values[~np.isnan(values)]
    if len(vals) == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(np.mean(vals))
    if n_boot <= 0 or len(vals) < 2:
        return (mean, float("nan"), float("nan"))
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(vals)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(vals, size=n, replace=True)
        boots[i] = np.mean(sample)
    boots.sort()
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    return (mean, lo, hi)

def load_metric_values_with_ci(csv_path: str, n_boot: int = 0, debug: bool=False) -> Dict[str, Tuple[float,float,float]]:
    """Retourne {metric: (mean, lo, hi)} en lisant uniquement colonnes utiles si possible."""
    if not csv_path or not os.path.exists(csv_path):
        return {c: (float("nan"),)*3 for c in METRIC_COLS}

    # Lecture ciblée
    try:
        header = pd.read_csv(csv_path, nrows=0, engine="python")
        use_cols = [c for c in METRIC_COLS if c in header.columns]
        if not use_cols:
            if debug:
                print(f"[WARN] Aucune colonne RAGAS dans: {csv_path}")
            return {c: (float("nan"),)*3 for c in METRIC_COLS}
        df = pd.read_csv(csv_path, usecols=use_cols, engine="python")
    except Exception as e:
        if debug:
            print(f"[WARN] Lecture ciblée échouée ({e}), tentative full CSV: {csv_path}")
        try:
            df = pd.read_csv(csv_path, engine="python")
            df = df[[c for c in METRIC_COLS if c in df.columns]]
        except Exception as e2:
            if debug:
                print(f"[ERROR] Lecture CSV impossible: {csv_path} ({e2})")
            return {c: (float("nan"),)*3 for c in METRIC_COLS}

    out: Dict[str, Tuple[float,float,float]] = {}
    for c in METRIC_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").to_numpy()
            out[c] = bootstrap_ci(s, n_boot=n_boot)
        else:
            out[c] = (float("nan"), float("nan"), float("nan"))
    return out


# =================================
# ====== Fonctions de plotting ====
# =================================

def plot_bar_ragas(means: List[Dict[str, float]], labels: List[str], outpath: str, title: str,
                   cis: Optional[List[Dict[str, Tuple[float,float,float]]]]=None):
    idx = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(max(10, len(labels)*0.9), 6))
    ms = [[m.get(c, np.nan) for m in means] for c in METRIC_COLS]

    for i, c in enumerate(METRIC_COLS):
        errs = None
        if cis:
            lo = np.array([ci[c][0]-ci[c][1] if not np.isnan(ci[c][1]) else np.nan for ci in cis])
            hi = np.array([ci[c][2]-ci[c][0] if not np.isnan(ci[c][2]) else np.nan for ci in cis])
            errs = [lo, hi]
        ax.bar(idx + i*width - width*1.5, ms[i], width, label=c, yerr=errs if cis else None, capsize=3)

    ax.set_ylim(0, 1.05)
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Score moyen")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def plot_heatmap_metrics(matrix: np.ndarray, row_labels: List[str], col_labels: List[str], outpath: str, title: str):
    fig, ax = plt.subplots(figsize=(max(7, len(col_labels)*0.9), max(5, len(row_labels)*0.5)))
    im = ax.imshow(matrix, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Score")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def plot_scatter_rank_vs_metric(rank_scores: List[float], ragas_means: List[float], outpath: str, title: str, xlab: str, ylab: str):
    # filtre les paires valides (pas de NaN)
    xs, ys = [], []
    for x, y in zip(rank_scores, ragas_means):
        if pd.notna(x) and pd.notna(y):
            xs.append(float(x))
            ys.append(float(y))
    if len(xs) == 0:
        # rien à tracer
        return False
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(xs, ys)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return True


# ============================================================
# ====== Agrégation BLEU/ROUGE-L (référence, k0/k1/k2)  ======
# ============================================================

RE_MODEL = re.compile(r"(?:^|/)(general|medical)(?:/|$)", re.IGNORECASE)
RE_K     = re.compile(r"(?:^|/)k([012])(?:/|$)", re.IGNORECASE)

def cat_from_path(path: str) -> Optional[str]:
    p = os.path.normpath(path).replace("\\", "/").lower()
    m = RE_MODEL.search(p); k = RE_K.search(p)
    if not m or not k: return None
    return f"{m.group(1).lower()}_k{k.group(1)}"

def read_scores(csv_path: str) -> Tuple[pd.DataFrame, Optional[str], Optional[str]]:
    try:
        df = pd.read_csv(csv_path, sep=";")
    except Exception:
        df = pd.read_csv(csv_path)
    colmap = {c.lower(): c for c in df.columns}
    def getcol(*names):
        for n in names:
            if n in colmap: return colmap[n]
        return None
    c_bleu   = getcol("bleu","BLEU")
    c_rougel = getcol("rouge-l","rouge_l","ROUGE-L","rougel")
    if c_bleu:   df[c_bleu]   = pd.to_numeric(df[c_bleu], errors="coerce")
    if c_rougel: df[c_rougel] = pd.to_numeric(df[c_rougel], errors="coerce")
    return df, c_bleu, c_rougel

def aggregate_reference(roots: List[str], debug=False):
    paths = []
    for r in roots:
        paths.extend(glob.glob(os.path.join(r, "**", "scores_bleu_rouge.csv"), recursive=True))
    if debug: print(f"[DEBUG] {len(paths)} fichiers 'scores_bleu_rouge.csv' trouvés.")

    buckets = {}  # cat -> cfg_dir -> {'bleu':[], 'rougel':[]}
    for p in paths:
        cat = cat_from_path(p)
        if not cat:
            if debug: print(f"[SKIP] Catégorie introuvable pour {p}")
            continue
        df, c_bleu, c_rougel = read_scores(p)
        if df.empty or (c_bleu is None and c_rougel is None):
            if debug: print(f"[WARN] Fichier vide/incomplet: {p}")
            continue
        cfg_dir = os.path.normpath(os.path.dirname(p)).replace("\\","/")
        if cat not in buckets: buckets[cat] = {}
        if cfg_dir not in buckets[cat]: buckets[cat][cfg_dir] = {"bleu": [], "rougel": []}
        if c_bleu:   buckets[cat][cfg_dir]["bleu"].extend(df[c_bleu].dropna().tolist())
        if c_rougel: buckets[cat][cfg_dir]["rougel"].extend(df[c_rougel].dropna().tolist())

    per_config = {}
    rows_summary = []
    order = ["general_k0","general_k1","general_k2","medical_k0","medical_k1","medical_k2"]
    for cat in order:
        cfgs = buckets.get(cat, {})
        items = []
        all_m_bleu, all_m_rougel = [], []
        total_rows = 0
        for cfg_dir, vals in cfgs.items():
            b = np.array(vals["bleu"], dtype=float); r = np.array(vals["rougel"], dtype=float)
            mb = float(np.nanmean(b)) if b.size else np.nan
            mr = float(np.nanmean(r)) if r.size else np.nan
            nr = int((~np.isnan(b)).sum() + (~np.isnan(r)).sum())
            total_rows += nr
            items.append({"config_path": cfg_dir, "mean_bleu": mb, "mean_rougel": mr, "n_rows": nr})
            if not np.isnan(mb): all_m_bleu.append(mb)
            if not np.isnan(mr): all_m_rougel.append(mr)
        per_config[cat] = pd.DataFrame(items) if items else pd.DataFrame(columns=["config_path","mean_bleu","mean_rougel","n_rows"])
        rows_summary.append({
            "category": cat,
            "n_configs": len(cfgs),
            "n_rows": total_rows,
            "mean_bleu": float(np.mean(all_m_bleu)) if all_m_bleu else np.nan,
            "std_bleu": float(np.std(all_m_bleu, ddof=1)) if len(all_m_bleu)>1 else np.nan,
            "mean_rougel": float(np.mean(all_m_rougel)) if all_m_rougel else np.nan,
            "std_rougel": float(np.std(all_m_rougel, ddof=1)) if len(all_m_rougel)>1 else np.nan,
        })
    summary = pd.DataFrame(rows_summary)
    return per_config, summary

def bar_with_err(summary: pd.DataFrame, metric: str, outpath: str, title: str, order: Optional[List[str]]=None):
    default_order = ["general_k0","general_k1","general_k2","medical_k0","medical_k1","medical_k2"]
    order = order or default_order
    if summary.empty:
        print(f"[WARN] Résumé vide — pas de figure {outpath}")
        return
    df = summary.set_index("category").reindex(order)
    means = df[metric].to_numpy(dtype=float)
    errs_col = metric.replace("mean_", "std_") if metric.startswith("mean_") else None
    errs  = df[errs_col].to_numpy(dtype=float) if errs_col and errs_col in df.columns else None
    labels = [c.replace("_", "/") for c in order]

    fig, ax = plt.subplots(figsize=(max(6, len(labels)*1.6), 5))
    ax.bar(np.arange(len(labels)), means, yerr=errs, capsize=3)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(metric.replace("mean_", "").upper())
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def box_per_category(per_config: dict, metric_key: str, outpath: str, title: str, order: Optional[List[str]]=None):
    default_order = ["general_k0","general_k1","general_k2","medical_k0","medical_k1","medical_k2"]
    order = order or default_order
    data, labels = [], []
    for cat in order:
        df = per_config.get(cat)
        if df is None or df.empty:
            continue
        vals = pd.to_numeric(df[metric_key], errors="coerce").dropna().to_numpy()
        if vals.size == 0:
            continue
        data.append(vals); labels.append(cat.replace("_","/"))
    if not data:
        print(f"[WARN] Aucun data pour boxplot {metric_key}, rien à tracer ({outpath})")
        return
    fig, ax = plt.subplots(figsize=(max(6, len(labels)*1.6), 5))
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_title(title)
    ax.set_ylabel(metric_key.upper())
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


# ====================
# ====== Main ========
# ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking", required=True, help="CSV de ranking (ex: rouge_ranking.csv)")
    ap.add_argument("--ragas-dir", required=True, help="Dossier des rapports RAGAS (avec *.meta.json)")
    ap.add_argument("--topk", type=int, default=10, help="Top-K par catégorie à visualiser")
    ap.add_argument("--outdir", default="figs_top10", help="Dossier de sortie des figures")
    ap.add_argument("--sort-col", default=None, help="Colonne de tri dans le ranking (auto si omis)")
    ap.add_argument("--n-boot", dest="n_boot", type=int, default=0, help="Bootstrap iterations pour CI (0 = off)")
    ap.add_argument("--scores-roots", nargs="+", default=["grid_outputs"],
                   help="Racines à scanner pour scores_bleu_rouge.csv (k0/k1/k2)")
    ap.add_argument("--only-buckets", default="",
                   help='Restreindre aux buckets listés, ex: "general/k1" ou "general/k1,medical/k2"')
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    only_list = parse_only_buckets_arg(args.only_buckets)  # ex: ['general/k1', 'medical/k2']
    only_set = set(only_list) if only_list else None

    # ---------- (A) Viz TOP-K par catégorie avec RAGAS ----------
    if args.debug:
        print(f"[DEBUG] Lecture ranking: {args.ranking}")
    rank_df, sort_col = load_ranking_csv(args.ranking, sort_col=args.sort_col)
    if args.debug:
        print(f"[DEBUG] Colonne de tri: {sort_col}")

    # colonne chemin vers JSONL attendue
    path_col = None
    for cand in ["jsonl_path", "path", "input"]:
        if cand in rank_df.columns:
            path_col = cand
            break
    if path_col is None:
        raise ValueError("Le ranking doit contenir une colonne 'jsonl_path' (ou 'path'/'input').")

    # 2) Index RAGAS
    meta_index = index_ragas_reports(args.ragas_dir, debug=args.debug)

    # 3) Ajoute catégorie à chaque ligne du ranking
    cats = []
    for p in rank_df[path_col].astype(str).tolist():
        cat = category_from_path(p)
        cats.append(f"{cat[0]}/{cat[1]}" if cat else "")
    rank_df = rank_df.copy()
    rank_df["__category"] = cats

    # Restreint au besoin
    if only_set:
        before = len(rank_df)
        rank_df = rank_df[rank_df["__category"].isin(only_set)].copy()
        if args.debug:
            print(f"[DEBUG] Filtrage only-buckets: {before} -> {len(rank_df)} lignes")

    # 4) Itère sur chaque catégorie
    global_rows = []
    cats_to_process = [(m,k) for (m,k) in CATEGORIES
                       if (only_set is None or f"{m}/{k}" in only_set)]

    if not cats_to_process:
        print("[WARN] Aucun bucket à traiter (vérifie --only-buckets).")

    for (model_lab, k_lab) in cats_to_process:
        cat_key = f"{model_lab}/{k_lab}"
        df_cat = rank_df[rank_df["__category"] == cat_key]
        if df_cat.empty:
            print(f"[WARN] Aucune config pour catégorie {cat_key}")
            continue

        top = df_cat.head(args.topk).copy()
        # export CSV des sélections
        sel_csv = os.path.join(args.outdir, f"{model_lab}_{k_lab}__top{len(top)}.csv")
        top.to_csv(sel_csv, index=False, encoding="utf-8")
        print(f"[OK] Export sélection {model_lab}_{k_lab}: {sel_csv}")

        # 5) Associe metrics.csv et charge moyennes/CI
        means_list: List[Dict[str, float]] = []
        cis_list:   List[Dict[str, Tuple[float,float,float]]] = []
        labels:     List[str] = []
        rank_scores = top[sort_col].tolist()

        missing = 0
        for p in top[path_col].astype(str).tolist():
            mcsv = find_metrics_csv_for_jsonl(p, meta_index)
            label = config_label_from_path(p)
            labels.append(label)

            if args.debug:
                print(f"[DEBUG] {label}\n        JSONL: {p}\n        metrics.csv: {mcsv if mcsv else '(introuvable)'}")

            cis = load_metric_values_with_ci(mcsv, n_boot=args.n_boot, debug=args.debug)
            means = {k: v[0] for k, v in cis.items()}
            means_list.append(means)
            cis_list.append(cis)
            if not mcsv:
                missing += 1

        if missing:
            print(f"[WARN] {missing}/{len(top)} config(s) sans metrics.csv pour {model_lab}_{k_lab}.")

        # 6) Si aucune métrique exploitable, on skippe les plots RAGAS
        mat = np.array([[m.get(c, np.nan) for c in METRIC_COLS] for m in means_list], dtype=float)
        all_nan = mat.size == 0 or np.all(np.isnan(mat))
        if all_nan:
            print(f"[SKIP] Pas de métriques RAGAS exploitables pour {model_lab}_{k_lab} (plots ignorés).")
        else:
            # 6.a — Barres RAGAS
            out_bar = os.path.join(args.outdir, f"{model_lab}_{k_lab}__ragas_bars.png")
            plot_bar_ragas(means_list, labels, out_bar, title=f"{model_lab}/{k_lab} — RAGAS (moyennes)",
                           cis=(cis_list if args.n_boot > 0 else None))
            print(f"[OK] {out_bar}")

            # 6.b — Heatmap
            out_heat = os.path.join(args.outdir, f"{model_lab}_{k_lab}__ragas_heatmap.png")
            plot_heatmap_metrics(mat, labels, METRIC_COLS, out_heat,
                                 title=f"{model_lab}/{k_lab} — RAGAS Heatmap")
            print(f"[OK] {out_heat}")

            # 6.c — Scatter Ranking vs moyenne RAGAS
            row_means = []
            for r in mat:
                row_means.append(float(np.nanmean(r)) if not np.all(np.isnan(r)) else np.nan)
            out_scatter = os.path.join(args.outdir, f"{model_lab}_{k_lab}__ranking_vs_ragas.png")
            ok_scatter = plot_scatter_rank_vs_metric(
                rank_scores,
                row_means,
                out_scatter,
                title=f"{model_lab}/{k_lab} — {sort_col} vs Moyenne RAGAS",
                xlab=sort_col,
                ylab="Moyenne RAGAS"
            )
            if ok_scatter:
                print(f"[OK] {out_scatter}")
            else:
                print(f"[SKIP] Scatter non tracé (aucune paire valide) pour {model_lab}_{k_lab}.")

        # accumulate pour résumé global
        for _, row in top.iterrows():
            global_rows.append({
                "category": cat_key,
                "label": config_label_from_path(str(row[path_col])),
                "jsonl_path": row[path_col],
                "rank_score": row[sort_col]
            })

    # 7) Résumé global des sélections
    if global_rows:
        gdf = pd.DataFrame(global_rows)
        out_sum = os.path.join(args.outdir, "summary_selection_topk.csv")
        gdf.to_csv(out_sum, index=False, encoding="utf-8")
        print(f"[OK] Résumé global: {out_sum}")
    else:
        print("[WARN] Aucune sélection dans aucune catégorie — rien à résumer.")

    # ---------- (B) Viz de référence BLEU/ROUGE-L pour k0/k1/k2 (general/medical) ----------
    print("\n[INFO] Agrégation des scores BLEU/ROUGE-L (référence) pour k0/k1/k2 …")
    per_config, summary = aggregate_reference(args.scores_roots, debug=args.debug)

    # Si --only-buckets, on filtre aussi ces tableaux
    if only_set:
        # map 'general/k1' -> 'general_k1'
        keep_cats = [b.replace("/", "_") for b in only_set]
        if not summary.empty:
            summary = summary[summary["category"].isin(keep_cats)].copy()
        per_config = {k:v for k,v in per_config.items() if k in keep_cats}

    # Exports CSV
    ref_sum_csv = os.path.join(args.outdir, "k012_reference_metrics_summary.csv")
    if not summary.empty:
        summary.to_csv(ref_sum_csv, index=False)
        print(f"[OK] {ref_sum_csv}")
    else:
        print(f"[WARN] Pas de summary référence à exporter (filtrage trop strict ?).")

    rows = []
    for cat, df in per_config.items():
        if df is None or df.empty: 
            continue
        d = df.copy(); d.insert(0, "category", cat)
        rows.append(d)
    if rows:
        ref_cfg_csv = os.path.join(args.outdir, "k012_reference_per_config.csv")
        pd.concat(rows, ignore_index=True).to_csv(ref_cfg_csv, index=False)
        print(f"[OK] {ref_cfg_csv}")
    else:
        print("[WARN] Aucune config agrégée en référence (vérifie --scores-roots / --only-buckets).")

    # Figures de référence (ordre conditionné par filtrage éventuel)
    if not summary.empty:
        if only_set:
            order = [b.replace("/", "_") for b in only_set]
        else:
            order = ["general_k0","general_k1","general_k2","medical_k0","medical_k1","medical_k2"]

        bar_with_err(summary, "mean_rougel", os.path.join(args.outdir, "rougel_bar_k012.png"),
                     "ROUGE-L — par catégorie", order=order)
        bar_with_err(summary, "mean_bleu", os.path.join(args.outdir, "bleu_bar_k012.png"),
                     "BLEU — par catégorie", order=order)
        print("[OK] Bar charts référence enregistrés.")

        box_per_category(per_config, "mean_rougel", os.path.join(args.outdir, "rougel_box_k012.png"),
                         "ROUGE-L — distribution par catégorie (moyennes par config)", order=order)
        box_per_category(per_config, "mean_bleu", os.path.join(args.outdir, "bleu_box_k012.png"),
                         "BLEU — distribution par catégorie (moyennes par config)", order=order)
        print("[OK] Boxplots référence enregistrés.")
    else:
        print("[SKIP] Pas de figures de référence (summary vide).")

if __name__ == "__main__":
    main()









