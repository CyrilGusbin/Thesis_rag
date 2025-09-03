
import os
import csv
import argparse
from itertools import product
from datetime import datetime

def slug(x) -> str:
    s = str(x).replace("/", "-")
    keep = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._"
    s = "".join(ch if ch in keep else "_" for ch in s)
    return s[:140]

def patch_and_run(model_label: str, k: int, gen_params: dict, out_dir: str):
    """
    Patche benchmark.generate_response_featherless pour injecter gen_params
    et redirige les chemins d'output dans out_dir, puis lance run_combination().
    """
    import json, time, random
    import benchmark as bench

    os.makedirs(out_dir, exist_ok=True)

    # Rediriger tous les outputs vers ce run
    bench.responses_root   = out_dir
    bench.ragas_dir        = os.path.join(out_dir, "ragas_txt")
    bench.ragas_jsonl_root = os.path.join(out_dir, "ragas_jsonl")
    bench.scores_csv       = os.path.join(out_dir, "scores_bleu_rouge.csv")
    bench.log_path         = os.path.join(out_dir, "benchmark_logs.txt")

    # Patch generate_response_featherless (merge payloads)
    orig_fn = bench.generate_response_featherless

    def generate_response_featherless_patched(prompt: str, model: str,
                                              max_retries: int = 4,
                                              base_delay: float = 1.5,
                                              timeout_s: int = 180) -> str:
        if not bench.FEATHERLESS_API_KEY:
            raise RuntimeError("FEATHERLESS_API_KEY manquante dans l'environnement.")

        url = "https://api.featherless.ai/v1/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {bench.FEATHERLESS_API_KEY}"
        }
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": 200,
            "temperature": 0.3,
            "top_p": 0.9,
            "top_k": 0,
            "min_p": 0,
            "repetition_penalty": 1.2,
            "enable_thinking": True,
            "stop": bench.STOP_SEQUENCES
        }
        if gen_params:
            payload.update(gen_params)

        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = bench.requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
                status = resp.status_code
                if status == 200:
                    data = resp.json()
                    return data.get("choices", [{}])[0].get("text", "").strip()

                if status in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        delay = float(retry_after)
                    else:
                        delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    print(f"Featherless {model} a renvoyé {status}. Tentative {attempt}/{max_retries}. "
                          f"Attente {delay:.1f}s avant retry.")
                    time.sleep(delay)
                    continue

                print(f"Erreur API Featherless ({model}): {status} {resp.text[:500]}")
                return "[Erreur de génération]"

            except bench.requests.Timeout as e:
                last_err = e
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                print(f"Timeout Featherless à la tentative {attempt}/{max_retries}. "
                      f"Attente {delay:.1f}s avant retry.")
                time.sleep(delay)
            except Exception as e:
                last_err = e
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                print(f"Erreur API ({type(e).__name__}): {e}. Tentative {attempt}/{max_retries}. "
                      f"Attente {delay:.1f}s avant retry.")
                time.sleep(delay)

        print(f"Echec permanent d'appel Featherless après {max_retries} tentatives. Dernière erreur: {last_err}")
        return "[Erreur de génération]"

    bench.generate_response_featherless = generate_response_featherless_patched

    try:
        bench.run_combination(model_label, k_per_modality=k)
    finally:
        # Restaure la fonction originale
        bench.generate_response_featherless = orig_fn

def parse_bool_tokens(s: str):
    vals = []
    for tok in s.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        vals.append(t in ("true", "1", "yes", "y"))
    return vals

def main():
    ap = argparse.ArgumentParser(description="Grid search pour le benchmark RAG.")
    ap.add_argument("--out-root", default="grid_outputs", help="Dossier racine pour les résultats")
    ap.add_argument("--models", default="medical,general",
                    help="Labels modèle séparés par virgules (ex: medical,general)")
    ap.add_argument("--ks", default="1,2", help="Valeurs de k (séparées par des virgules)")
    ap.add_argument("--temperatures", default="0.0,0.1,0.2,0.3", help="Liste des temperature")
    ap.add_argument("--top-ps", dest="top_ps", default="0.9,0.95", help="Liste des top_p")
    ap.add_argument("--max-tokens", dest="max_tokens", default="250,500", help="Liste des max_tokens")
    ap.add_argument("--rep-penalties", default="1.0,1.1,1.2", help="Liste des repetition_penalty")
    ap.add_argument("--thinking", default="true,false", help='Liste "true/false" pour enable_thinking')
    ap.add_argument("--dry-run", action="store_true", help="Affiche le plan sans exécuter")
    args = ap.parse_args()

    model_labels = [x.strip() for x in args.models.split(",") if x.strip()]
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    temperatures = [float(x) for x in args.temperatures.split(",") if x.strip()]
    top_ps = [float(x) for x in args.top_ps.split(",") if x.strip()]
    max_tokens_list = [int(x) for x in args.max_tokens.split(",") if x.strip()]
    repetition_penalties = [float(x) for x in args.rep_penalties.split(",") if x.strip()]
    enable_thinking_vals = parse_bool_tokens(args.thinking)

    os.makedirs(args.out_root, exist_ok=True)
    index_csv = os.path.join(args.out_root, "experiments_index.csv")
    new_index = not os.path.exists(index_csv)

    # Produit cartésien génération
    payloads = [
        {
            "temperature": t,
            "top_p": tp,
            "max_tokens": mt,
            "repetition_penalty": rp,
            "enable_thinking": et,
        }
        for t, tp, mt, rp, et in product(
            temperatures, top_ps, max_tokens_list, repetition_penalties, enable_thinking_vals
        )
    ]

    plan = [(ml, k, p) for ml, k, p in product(model_labels, ks, payloads)]

    print(f"[GRID] modèles={model_labels} | k={ks}")
    print(f"[GRID] payloads: T={len(temperatures)} × TP={len(top_ps)} × MT={len(max_tokens_list)} × RP={len(repetition_penalties)} × TH={len(enable_thinking_vals)} = {len(payloads)}")
    print(f"[GRID] total expériences = {len(plan)}")

    if args.dry_run:
        for i, (ml, k, p) in enumerate(plan, 1):
            print(f"{i:03d}. {ml} | k={k} | {p}")
        return

    with open(index_csv, "a", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv, delimiter=";")
        if new_index:
            writer.writerow([
                "timestamp", "out_dir",
                "model_label", "k",
                "temperature", "top_p", "max_tokens",
                "repetition_penalty", "enable_thinking"
            ])

        for i, (model_label, k, gen_params) in enumerate(plan, 1):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(
                args.out_root,
                slug(model_label),
                f"k{k}",
                f"T{gen_params['temperature']}_TP{gen_params['top_p']}_MT{gen_params['max_tokens']}_"
                f"RP{gen_params['repetition_penalty']}_TH{int(gen_params['enable_thinking'])}__{ts}"
            )
            print(f"\n[{i}/{len(plan)}] Run → {out_dir}")
            os.makedirs(out_dir, exist_ok=True)

            try:
                patch_and_run(model_label, k, gen_params, out_dir)
            except Exception as e:
                print(f"[ERR] Expérience échouée: {e}")

            writer.writerow([
                ts, out_dir, model_label, k,
                gen_params["temperature"], gen_params["top_p"], gen_params["max_tokens"],
                gen_params["repetition_penalty"], gen_params["enable_thinking"]
            ])

    print("\n[OK] Grid search terminée.")
    print(f"[INDEX] {index_csv}")

if __name__ == "__main__":
    main()


