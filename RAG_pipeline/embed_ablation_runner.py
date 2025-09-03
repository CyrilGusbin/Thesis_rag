
import argparse
import os
import re
import sys
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent

def print_header(txt: str):
    bar = "=" * max(8, len(txt) + 8)
    print(f"\n{bar}\n{txt}\n{bar}")

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)

def run_cmd(cmd_list):
    print(">>>", " ".join(cmd_list))
    subprocess.run(cmd_list, check=True)

def patch_embedding_model(model_id: str):
    target = ROOT / "get_embedding_function.py"
    if not target.exists():
        raise FileNotFoundError(f"get_embedding_function.py introuvable: {target}")
    src = target.read_text(encoding="utf-8")
    new_src, n = re.subn(
        r'^MODEL_ID\s*=\s*["\'].*?["\']\s*$',
        f'MODEL_ID = "{model_id}"',
        src, count=1, flags=re.MULTILINE
    )
    if n == 0:
        raise RuntimeError("Impossible de patcher MODEL_ID dans get_embedding_function.py")
    target.write_text(new_src, encoding="utf-8")
    print(f"✔ Patched embedding MODEL_ID -> {model_id}")

def rebuild_chroma():
    script = ROOT / "populate_database.py"
    if not script.exists():
        raise FileNotFoundError(f"populate_database.py introuvable: {script}")
    run_cmd([sys.executable, str(script), "--reset"])

def clean_benchmark_outputs():
    bo = ROOT / "benchmark_outputs"
    (bo / "ragas_jsonl").mkdir(parents=True, exist_ok=True)
    # Vide ragas_jsonl
    for p in (bo / "ragas_jsonl").glob("*"):
        try: p.unlink()
        except: pass
    # Vide réponses
    for d in bo.glob("responses_*_base"):
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
    # Supprime logs & CSV pour éviter mélange
    for p in bo.glob("benchmark_*_base.txt"):
        try: p.unlink()
        except: pass
    csv = bo / "scores_bleu_rouge.csv"
    if csv.exists():
        try: csv.unlink()
        except: pass
    print("✔ Cleaned benchmark_outputs (ragas_jsonl, responses_*_base, logs, CSV)")

def run_benchmark(model_label: str, k: int):
    script = ROOT / "benchmark.py"
    if not script.exists():
        raise FileNotFoundError(f"benchmark.py introuvable: {script}")
    run_cmd([sys.executable, str(script), "--model", model_label, "--k", str(k)])
    # JSONL attendu :
    jsonl = ROOT / "benchmark_outputs" / "ragas_jsonl" / f"bench_{model_label}_k{k}.jsonl"
    if not jsonl.exists():
        raise FileNotFoundError(f"JSONL RAGAS introuvable: {jsonl}")
    # Log benchmark :
    bench_log = ROOT / "benchmark_outputs" / f"benchmark_{model_label}_base.txt"
    return jsonl, bench_log

def copy_with_emb_suffix(src: Path, dst_dir: Path, emb_tag: str) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    emb_sfx = sanitize(emb_tag)
    dst = dst_dir / (src.stem + f"__EMB-{emb_sfx}" + src.suffix)
    shutil.copy2(src, dst)
    print(f"✔ Copied JSONL -> {dst}")
    return dst

def copy_bench_log(src_log: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_log.exists():
        dst = dst_dir / src_log.name
        shutil.copy2(src_log, dst)
        print(f"✔ Copied bench log -> {dst}")

def run_ragas(jsonl_path: Path, outdir: Path, ragas_llm: str, ragas_emb: str):
    script = ROOT / "run_ragas_eval.py"
    if not script.exists():
        raise FileNotFoundError(f"run_ragas_eval.py introuvable: {script}")
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(script),
        "--input", str(jsonl_path),
        "--llm", ragas_llm,
        "--emb", ragas_emb,
        "--outdir", str(outdir)
    ]
    run_cmd(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-med", required=True,
                    help="Embedding 'médical' (ex: NeuML/pubmedbert-base-embeddings)")
    ap.add_argument("--emb-gen", required=True,
                    help="Embedding 'général' (ex: sentence-transformers/paraphrase-multilingual-mpnet-base-v2)")
    ap.add_argument("--models", default="medical,general",
                    help="csv des modèles LLM (medical,general)")
    ap.add_argument("--ks", default="1,2",
                    help="csv des k (1,2)")
    ap.add_argument("--ragas-dir", default=str(ROOT / "ragas_reports"),
                    help="(compat) ignoré au profit du dossier de run isolé")
    ap.add_argument("--outdir", default=str(ROOT / "figs_embed_ablation"),
                    help="(compat) non utilisé ici")
    ap.add_argument("--topk", type=int, default=10,
                    help="(compat) non utilisé ici")
    ap.add_argument("--n-boot", type=int, default=0,
                    help="(compat) non utilisé ici")
    ap.add_argument("--ragas-llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--ragas-emb", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--run-tag", default=None,
                    help="Nom du sous-dossier de run (sinon timestamp)")
    ap.add_argument("--no-isolate", action="store_true",
                    help="Ne pas nettoyer benchmark_outputs/* (mélange possible)")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    # Dossier de run isolé
    tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = ROOT / "experiments" / "emb_ablation" / tag
    run_root.mkdir(parents=True, exist_ok=True)
    print_header(f"RUN ROOT: {run_root}")

    emb_sets = [("med", args.emb_med), ("gen", args.emb_gen)]

    for short_tag, emb_model in emb_sets:
        print_header(f"Embedding: {short_tag} | {emb_model}")

        # 1) Patch embedding
        patch_embedding_model(emb_model)

        # 2) Isolation “globale” optionnelle
        if not args.no_isolate:
            clean_benchmark_outputs()

        # 3) Rebuild Chroma
        rebuild_chroma()

        # 4) Dossiers dédiés à cet embedding dans la run
        emb_root = run_root / f"EMB-{sanitize(emb_model)}"
        jsonl_dir = emb_root / "jsonl"
        ragas_dir = emb_root / "ragas_reports"
        logs_dir  = emb_root / "bench_logs"

        for mdl in models:
            for k in ks:
                print(f"\n--- Benchmark: model={mdl}, k={k} ---")
                jsonl, bench_log = run_benchmark(mdl, k)

                # copie JSONL suffixé vers dossier de run
                jsonl_tagged = copy_with_emb_suffix(jsonl, jsonl_dir, emb_model)
                # copie log bench
                copy_bench_log(bench_log, logs_dir)
                # run RAGAS dans dossier isolé
                run_ragas(jsonl_tagged, ragas_dir, args.ragas_llm, args.ragas_emb)

    print(f"\n✅ Done. Tous les artefacts sont dans: {run_root}")

if __name__ == "__main__":
    main()
