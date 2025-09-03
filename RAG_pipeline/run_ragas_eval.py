

import os
import json
import argparse
import time
import sys
import platform
import re
from datetime import datetime
from datasets import Dataset
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas import evaluate
from ragas.run_config import RunConfig

# -------------------- Utils --------------------

def warmup_llm(llm, debug=False):
    try:
        if debug:
            print("[DEBUG] Warm-up du LLM pour éviter les timeouts...", flush=True)
        _ = llm.invoke([("human", "Réponds simplement OK.")])
        if debug:
            print("[DEBUG] Warm-up terminé.", flush=True)
    except Exception as e:
        print(f"[WARN] Échec du warm-up : {e}", flush=True)
        time.sleep(2)

def _results_to_df(results):
    """Récupère un DataFrame par-échantillon depuis EvaluationResult (selon version ragas)."""
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return None
    df = None
    try:
        if hasattr(results, "to_pandas"):
            df = results.to_pandas()
        elif hasattr(results, "to_dataframe"):
            df = results.to_dataframe()
        elif hasattr(results, "results"):
            df = results.results
        elif hasattr(results, "df"):
            df = results.df
        if df is not None and not isinstance(df, pd.DataFrame):
            import pandas as pd  # type: ignore
            df = pd.DataFrame(df)
    except Exception:
        df = None
    return df

def _print_metric_coverage(results, metrics):
    df = _results_to_df(results)
    if df is None:
        return
    n_total = len(df)
    print("\n----- Couverture par métrique -----", flush=True)
    for m in metrics:
        name = getattr(m, "name", str(m))
        if name in df.columns:
            scored = int(df[name].count())  # NaN ignorés
            print(f"{name}: {scored}/{n_total}", flush=True)
    print("-----------------------------------", flush=True)

def _compute_length_feats(records):
    feats = []
    for rec in records:
        q = rec.get("question", "") or ""
        ans = rec.get("answer", "") or ""
        ctxs = rec.get("contexts", []) or []
        ctx_sum = sum(len(c or "") for c in ctxs if isinstance(c, str))
        feats.append({
            "q_len": len(q),
            "a_len": len(ans),
            "ctx_count": len(ctxs),
            "ctx_sum": ctx_sum,
            "q_head": (q[:120].replace("\n", " ") if isinstance(q, str) else ""),
        })
    return feats

def _safe_pkg_version(pkg_name):
    try:
        import importlib.metadata as md
        return md.version(pkg_name)
    except Exception:
        return "unknown"

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")

def _slugify(s: str) -> str:
    s = _SLUG_RE.sub("-", s.strip())
    return s[:120] if len(s) > 120 else s

def _derive_prefix_from_input(input_path: str, outdir: str, llm: str, emb: str) -> str:
    os.makedirs(outdir or ".", exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]
    base = _slugify(base)
    llm_tag = _slugify(llm.replace("/", "-"))
    emb_tag = _slugify(emb.replace("/", "-"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{base}__{llm_tag}__{emb_tag}__{ts}"
    return os.path.join(outdir, fname)

# -------- Extraction des scores agrégés (moyennes) --------

def _overall_from_df(df, metrics):
    overall = {}
    if df is None:
        return overall
    for m in metrics:
        name = getattr(m, "name", str(m))
        if name in df.columns:
            try:
                overall[name] = float(df[name].mean(skipna=True))
            except Exception:
                pass
    return overall

def _overall_from_result_object(results):
    """
    Récupère un dict {metric: score} depuis l'objet results si possible.
    Fallback robuste: parse le str(results) pour { 'metric': float }.
    """
    # direct mapping ?
    if isinstance(results, dict):
        return {k: float(v) for k, v in results.items() if _is_number(v)}
    # méthodes usuelles
    for attr in ("overall", "scores", "aggregates"):
        if hasattr(results, attr):
            val = getattr(results, attr)
            if isinstance(val, dict):
                return {k: float(v) for k, v in val.items() if _is_number(v)}
    # as dict-like
    if hasattr(results, "to_dict"):
        try:
            d = results.to_dict()  # type: ignore
            if isinstance(d, dict):
                return {k: float(v) for k, v in d.items() if _is_number(v)}
        except Exception:
            pass
    # fallback: parse string
    try:
        import ast, re as _re
        txt = str(results)
        # tenter eval sûr si ça ressemble à un dict
        if txt.strip().startswith("{") and txt.strip().endswith("}"):
            d = ast.literal_eval(txt)
            if isinstance(d, dict):
                return {k: float(v) for k, v in d.items() if _is_number(v)}
        # sinon extraire pattern "name': 0.1234"
        pairs = _re.findall(r"([A-Za-z_][A-Za-z0-9_]*?)['\"]?\s*:\s*([0-9]*\.?[0-9]+)", txt)
        out = {}
        for k, v in pairs:
            try:
                out[k] = float(v)
            except Exception:
                pass
        return out
    except Exception:
        return {}

def _is_number(x):
    try:
        float(x); return True
    except Exception:
        return False

def _extract_overall_scores(results, metrics):
    """Prend la moyenne depuis le DF si possible; sinon depuis l’objet results."""
    df = _results_to_df(results)
    overall = _overall_from_df(df, metrics)
    if overall:
        return overall
    return _overall_from_result_object(results)

# -------------------- Reporting --------------------

def _write_report(prefix, args, results, metrics, records, timings, llm_conf, emb_model):
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)

    df = _results_to_df(results)
    feats = _compute_length_feats(records)
    overall = _extract_overall_scores(results, metrics)

    # META JSON
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input": args.input,
        "llm_model": llm_conf.get("model"),
        "llm_base_url": llm_conf.get("base_url"),
        "llm_temperature": llm_conf.get("temperature"),
        "llm_max_tokens": llm_conf.get("max_tokens"),
        "llm_max_retries": llm_conf.get("max_retries"),
        "llm_request_timeout": llm_conf.get("request_timeout"),
        "embeddings_model": emb_model,
        "metrics": [getattr(m, "name", str(m)) for m in metrics],
        "dataset_size": len(records),
        "timings_secs": timings,
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "ragas_version": _safe_pkg_version("ragas"),
            "langchain_openai_version": _safe_pkg_version("langchain_openai"),
            "langchain_huggingface_version": _safe_pkg_version("langchain_huggingface"),
        },
    }
    with open(prefix + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # OVERALL scores (JSON + CSV)
    with open(prefix + ".ragas_overall.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)
    with open(prefix + ".ragas_overall.csv", "w", encoding="utf-8") as f:
        if overall:
            keys = list(overall.keys())
            f.write(",".join(keys) + "\n")
            f.write(",".join(f"{overall[k]:.6f}" for k in keys) + "\n")
        else:
            f.write("no_scores\n")

    # SUMMARY TXT
    with open(prefix + ".summary.txt", "w", encoding="utf-8") as f:
        f.write(f"# Ragas run summary\n")
        f.write(f"- Timestamp: {meta['timestamp']}\n")
        f.write(f"- Input: {args.input}\n")
        f.write(f"- Dataset size: {len(records)}\n")
        f.write(f"- LLM: {meta['llm_model']} @ {meta['llm_base_url']}\n")
        f.write(f"- Embeddings: {meta['embeddings_model']}\n")
        f.write(f"- Metrics: {', '.join(meta['metrics'])}\n")
        if overall:
            f.write("\n## Overall scores (moyennes)\n")
            for k, v in overall.items():
                f.write(f"- {k}: {v:.4f}\n")
        f.write("\n## Timings (sec)\n")
        for k, v in timings.items():
            f.write(f"- {k}: {v:.2f}\n")
        if df is not None:
            n_total = len(df)
            f.write("\n## Coverage\n")
            for m in metrics:
                name = getattr(m, "name", str(m))
                if name in df.columns:
                    scored = int(df[name].count())
                    f.write(f"- {name}: {scored}/{n_total}\n")
        else:
            f.write("\n(Per-record dataframe indisponible dans cette version de ragas.)\n")

    # METRICS CSV (détail par record + features)
    df_local = _results_to_df(results)
    if df_local is not None:
        try:
            import pandas as pd  # type: ignore
            fdf = df_local.copy()
            while len(feats) < len(fdf):
                feats.append({"q_len": 0, "a_len": 0, "ctx_count": 0, "ctx_sum": 0, "q_head": ""})
            fdf["q_len"] = [x["q_len"] for x in feats][:len(fdf)]
            fdf["a_len"] = [x["a_len"] for x in feats][:len(fdf)]
            fdf["ctx_count"] = [x["ctx_count"] for x in feats][:len(fdf)]
            fdf["ctx_sum"] = [x["ctx_sum"] for x in feats][:len(fdf)]
            fdf["q_head"] = [x["q_head"] for x in feats][:len(fdf)]
            fdf.to_csv(prefix + ".metrics.csv", index=False, encoding="utf-8")
        except Exception:
            with open(prefix + ".metrics.csv", "w", encoding="utf-8") as fcsv:
                cols = list(df_local.columns)
                fcsv.write(",".join(cols) + "\n")
                for _, row in df_local.iterrows():
                    fcsv.write(",".join([str(row.get(c, "")) for c in cols]) + "\n")

    # FAILS TXT
    if df_local is not None:
        with open(prefix + ".fails.txt", "w", encoding="utf-8") as f:
            for m in metrics:
                name = getattr(m, "name", str(m))
                if name not in df_local.columns:
                    continue
                import math
                nan_idx = [int(i) for i, v in enumerate(df_local[name].tolist()) if v is None or (isinstance(v, float) and math.isnan(v))]
                if not nan_idx:
                    continue
                f.write(f"## {name}: {len(nan_idx)} échec(s)\n")
                for i in nan_idx[:200]:
                    feat = feats[i] if i < len(feats) else {"q_len":0,"ctx_sum":0,"ctx_count":0,"q_head":""}
                    f.write(f"- idx {i} | q_len={feat['q_len']}, ctx_sum={feat['ctx_sum']}, "
                            f"ctx_count={feat['ctx_count']} | q_head='{feat['q_head']}'\n")
                f.write("\n")

# -------------------- Main --------------------

def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Fichier JSONL au format Ragas")
    parser.add_argument("--llm", required=True, help="Modèle Featherless (ex: Qwen/Qwen3-8B)")
    parser.add_argument("--emb", required=True, help="Modèle d'embeddings HF")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--report-prefix", default=None,
                        help="Chemin prefixe pour écrire un rapport (ex: reports/run1)")
    parser.add_argument("--outdir", default="reports",
                        help="Dossier de sortie si --report-prefix n'est pas fourni (défaut: reports)")
    args = parser.parse_args()

    if args.debug:
        print(f"[DEBUG] Lecture: {args.input}", flush=True)

    with open(args.input, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    t_read = time.time()

    if args.debug and records:
        print(f"[DEBUG] {len(records)} entrées chargées (aperçu clés: {sorted(records[0].keys())})", flush=True)

    ds = Dataset.from_list(records)

    cols = set(ds.column_names)
    if "reference" not in cols and "ground_truth" in cols:
        if args.debug:
            print("[DEBUG] Renommage de 'ground_truth' -> 'reference'", flush=True)
        ds = ds.rename_column("ground_truth", "reference")
        cols = set(ds.column_names)

    if args.debug:
        print(f"[DEBUG] Colonnes finales: {sorted(cols)}", flush=True)

    api_key = os.getenv("FEATHERLESS_API_KEY")
    if not api_key:
        raise RuntimeError("FEATHERLESS_API_KEY manquante dans l'environnement.")

    llm = ChatOpenAI(
        api_key=api_key,
        base_url="https://api.featherless.ai/v1",
        model=args.llm,
        temperature=0,
        max_tokens=4096,
        max_retries=6,
        request_timeout=240,
    )

    warmup_llm(llm, args.debug)
    t_llm = time.time()

    if args.debug:
        print(f"[DEBUG] Embeddings HF: {args.emb}", flush=True)
    embeddings = HuggingFaceEmbeddings(model_name=args.emb)

    metrics = []
    if {"question", "answer"}.issubset(cols):
        metrics.append(AnswerRelevancy())
    else:
        print("[INFO] AnswerRelevancy ignorée (il faut 'question' et 'answer').", flush=True)

    if {"answer", "contexts"}.issubset(cols):
        metrics.append(Faithfulness())
    else:
        print("[INFO] Faithfulness ignorée (il faut 'answer' et 'contexts').", flush=True)

    if {"contexts", "reference"}.issubset(cols):
        metrics.append(ContextPrecision())
        metrics.append(ContextRecall())
    else:
        print("[INFO] ContextPrecision/ContextRecall ignorées (il faut 'contexts' ET 'reference').", flush=True)

    if args.debug:
        print(f"[DEBUG] Métriques sélectionnées: {[m.name for m in metrics]}", flush=True)

    if not metrics:
        raise RuntimeError(
            "Aucune métrique ne peut être calculée avec les colonnes présentes. "
            "Assure-toi d'avoir au moins: "
            " - AnswerRelevancy: 'question','answer'\n"
            " - Faithfulness: 'answer','contexts'\n"
            " - ContextPrecision/Recall: 'contexts','reference'"
        )

    if args.debug:
        print("[DEBUG] Lancement de evaluate()…", flush=True)
    run_cfg = RunConfig(max_workers=2)
    t_eval0 = time.time()
    results = evaluate(dataset=ds, metrics=metrics, llm=llm, embeddings=embeddings, run_config=run_cfg)
    t_eval1 = time.time()

    print("\n===== Résultats Ragas (stdout) =====")
    print(results)
    _print_metric_coverage(results, metrics)

    prefix = args.report_prefix if args.report_prefix else _derive_prefix_from_input(args.input, args.outdir, args.llm, args.emb)

    timings = {
        "read_jsonl": t_read - t0,
        "llm_init+warmup": t_llm - t_read,
        "evaluate_total": t_eval1 - t_eval0,
        "total": time.time() - t0,
    }
    llm_conf = {
        "model": args.llm,
        "base_url": "https://api.featherless.ai/v1",
        "temperature": 0,
        "max_tokens": 4096,
        "max_retries": 6,
        "request_timeout": 240,
    }
    _write_report(prefix, args, results, metrics, records, timings, llm_conf, args.emb)
    print(f"\n[REPORT] Écrit :\n"
          f" - {prefix}.summary.txt\n"
          f" - {prefix}.metrics.csv (per-record)\n"
          f" - {prefix}.fails.txt\n"
          f" - {prefix}.meta.json\n"
          f" - {prefix}.ragas_overall.json\n"
          f" - {prefix}.ragas_overall.csv")

if __name__ == "__main__":
    main()


















































