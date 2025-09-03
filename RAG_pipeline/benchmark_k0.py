
import random
import os
import time
import json
import csv
import requests
import argparse
import sacrebleu
from rouge_score import rouge_scorer

# =========================
# === Inputs ===
# =========================
verif_cysto = "output_cleaned/verification/diagnostics_cysto"
verif_histo = "output_cleaned/verification/diagnostics_histo"
concl_cysto = "output_cleaned/verification/conclusions_cysto"
concl_histo = "output_cleaned/verification/conclusions_histo"

# ======================
# === Featherless API ==
# ======================
FEATHERLESS_API_KEY = os.getenv("FEATHERLESS_API_KEY", "")
FEATHERLESS_MODEL_MED = "Intelligent-Internet/II-Medical-8B"
FEATHERLESS_MODEL_GEN = "Qwen/Qwen3-8B"

# ==============
# === Prompt ===
# ==============
PROMPT_K0 = """
Tu es un assistant clinicien en cytologie/histologie.
Réponds en français et de manière factuelle **sans utiliser de connaissances externes**.
Si l'information est insuffisante pour conclure, dis-le clairement.

[CAS ACTUEL]
{query}

[CONSIGNES DE SORTIE]
- Réponse courte (3–6 phrases) ou puces
- Pas d'affirmations non étayées
- Si incertitude: mentionne-la
""".strip()

STOP_SEQUENCES = ["\n\n", "##", "Examen", "Cas actuel"]

# ========================
# === Helpers fichiers ===
# ========================
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def read_file(path):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

def find_first_with_prefix(folder, prefix):
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.startswith(prefix + "_") and f.endswith(".txt"):
            return f
    return None

# ========================
# === model call =======
# ========================
def generate_response_featherless(prompt: str, model: str,
                                  max_retries: int = 4,
                                  base_delay: float = 1.5,
                                  timeout_s: int = 180,
                                  temperature: float = 0.3,
                                  top_p: float = 0.9,
                                  repetition_penalty: float = 1.2,
                                  enable_thinking: bool = True,
                                  max_tokens: int = 200) -> str:
    if not FEATHERLESS_API_KEY:
        raise RuntimeError("FEATHERLESS_API_KEY manquante dans l'environnement.")

    url = "https://api.featherless.ai/v1/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {FEATHERLESS_API_KEY}"
    }
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 0,
        "min_p": 0,
        "repetition_penalty": repetition_penalty,
        "enable_thinking": enable_thinking,
        "stop": STOP_SEQUENCES
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("choices", [{}])[0].get("text", "").strip()

            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    delay = float(retry_after)
                else:
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                print(f"[Featherless {model}] {resp.status_code}. Retry {attempt}/{max_retries} dans {delay:.1f}s…")
                time.sleep(delay)
                continue

            print(f"[Featherless {model}] Erreur {resp.status_code}: {resp.text[:400]}")
            return "[Erreur de génération]"

        except requests.Timeout as e:
            last_err = e
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            print(f"[Featherless] Timeout (tentative {attempt}/{max_retries}). Retry dans {delay:.1f}s…")
            time.sleep(delay)
        except Exception as e:
            last_err = e
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            print(f"[Featherless] Exception {type(e).__name__}: {e}. Retry dans {delay:.1f}s…")
            time.sleep(delay)

    print(f"[Featherless] Échec après {max_retries} tentatives. Dernière erreur: {last_err}")
    return "[Erreur de génération]"

# =========================
# === Scores BLEU/ROUGE ===
# =========================
scorer_rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

def compute_bleu(reference: str, hypothesis: str) -> float:
    if not reference.strip() or not hypothesis.strip():
        return 0.0
    bleu = sacrebleu.corpus_bleu([hypothesis], [[reference]])
    return bleu.score

def compute_rouge_l(reference: str, hypothesis: str) -> float:
    if not reference.strip() or not hypothesis.strip():
        return 0.0
    scores = scorer_rouge.score(reference, hypothesis)
    return scores['rougeL'].fmeasure * 100.0

# ======================
# === RAGAS writers ====
# ======================
def write_ragas_txt(out_txt_dir: str, patient_id: str, question: str, ground_truth: str, answer: str):
    ensure_dir(out_txt_dir)
    path = os.path.join(out_txt_dir, f"{patient_id}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"PATIENT_ID: {patient_id}\n\n")
        f.write("[QUESTION]\n")
        f.write(question.strip() if question.strip() else "(vide)")
        f.write("\n\n[CONTEXTS]\n(aucun — baseline k=0)\n\n")
        f.write("[GROUND_TRUTH]\n")
        f.write(ground_truth.strip() if ground_truth.strip() else "(vide)")
        f.write("\n\n[ANSWER]\n")
        f.write(answer.strip() if answer.strip() else "(vide)")
        f.write("\n")
    return path

# ==========================
# === Patient processing ===
# ==========================
def process_patient(patient_id: str, out_file, model_name: str,
                    out_resp_dir: str, out_txt_dir: str,
                    temperature: float, top_p: float, repetition_penalty: float,
                    enable_thinking: bool, max_tokens: int):
    cysto_file = find_first_with_prefix(verif_cysto, patient_id)
    histo_file = find_first_with_prefix(verif_histo, patient_id)

    query_text = (read_file(os.path.join(verif_cysto, cysto_file)) if cysto_file else "") + "\n" + \
                 (read_file(os.path.join(verif_histo, histo_file)) if histo_file else "")
    query_text = query_text.strip()

    concl_text = (read_file(os.path.join(concl_cysto, cysto_file)) if cysto_file else "") + "\n" + \
                 (read_file(os.path.join(concl_histo, histo_file)) if histo_file else "")
    concl_text = concl_text.strip()

    if not query_text:
        return False, None, None, None

    prompt = PROMPT_K0.format(query=query_text)
    response = generate_response_featherless(
        prompt, model_name,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        enable_thinking=enable_thinking,
        max_tokens=max_tokens
    )

    out_file.write(f"=== Patient {patient_id} (k=0) ===\n\n")
    out_file.write("=== PROMPT ===\n\n" + prompt.strip() + "\n\n")
    out_file.write("=== RÉPONSE GÉNÉRÉE ===\n\n" + (response if response else "[Aucune réponse générée]") + "\n\n")

    ensure_dir(out_resp_dir)
    with open(os.path.join(out_resp_dir, f"{patient_id}.txt"), "w", encoding="utf-8") as f:
        f.write(response)

    write_ragas_txt(out_txt_dir, patient_id, question=query_text, ground_truth=concl_text, answer=response)

    bleu = compute_bleu(concl_text, response)
    rouge_l = compute_rouge_l(concl_text, response)

    record = {
        "question": query_text,
        "contexts": [],
        "answer": response or "",
        "ground_truth": concl_text or "",
        "reference": concl_text or ""
    }
    return True, (bleu, rouge_l), record

# =============
# === main ====
# =============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["medical", "general"], default="medical")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=200)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--enable_thinking", type=lambda x: str(x).lower() in ["1","true","yes","y"], default=True)

    # outputs directory
    parser.add_argument("--out-root", required=True,
                        help="Dossier racine des sorties (ex: grid_outputs/general/k0/T0.2_TP0.95_MT500_RP1.1_TH0__YYYYMMDD_HHMMSS)")

    args = parser.parse_args()

    model = FEATHERLESS_MODEL_MED if args.model == "medical" else FEATHERLESS_MODEL_GEN

    # chemins de sortie isolés par run
    ensure_dir(args.out_root)
    log_path = os.path.join(args.out_root, "benchmark_log.txt")
    responses_dir = os.path.join(args.out_root, "responses")
    ragas_txt_dir = os.path.join(args.out_root, "ragas_txt")
    ragas_jsonl_dir = os.path.join(args.out_root, "ragas_jsonl")
    scores_csv = os.path.join(args.out_root, "scores_bleu_rouge.csv")
    ensure_dir(ragas_jsonl_dir)

    # collecte patients
    all_files = []
    if os.path.isdir(verif_cysto):
        all_files += [f for f in os.listdir(verif_cysto) if f.endswith(".txt")]
    if os.path.isdir(verif_histo):
        all_files += [f for f in os.listdir(verif_histo) if f.endswith(".txt")]
    patient_ids = sorted(set(f.split("_")[0] for f in all_files))

    total_patients = 0
    skipped = []

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as out_file, \
         open(os.path.join(ragas_jsonl_dir, f"bench_{args.model}_k0.jsonl"), "w", encoding="utf-8") as jlf, \
         open(scores_csv, "w", newline="", encoding="utf-8") as csvf:

        writer = csv.writer(csvf, delimiter=";")
        writer.writerow(["patient_id", "model", "k_per_modality", "BLEU", "ROUGE-L"])

        N = len(patient_ids)
        for i, pid in enumerate(patient_ids, 1):
            print(f"[k=0] {args.model} | {i}/{N} | {pid} | "
                  f"T={args.temperature} TP={args.top_p} MT={args.max_tokens} RP={args.repetition_penalty} TH={int(args.enable_thinking)}")
            ok, scores, record = process_patient(
                pid, out_file, model,
                responses_dir, ragas_txt_dir,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                enable_thinking=args.enable_thinking,
                max_tokens=args.max_tokens
            )
            if not ok:
                skipped.append(pid)
                continue

            total_patients += 1
            bleu, rouge_l = scores
            writer.writerow([pid, model, 0, f"{bleu:.4f}", f"{rouge_l:.4f}"])
            jlf.write(json.dumps(record, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    with open(os.path.join(args.out_root, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"model={args.model}\n")
        f.write(f"patients={total_patients}\n")
        f.write(f"skipped={len(skipped)}\n")
        if skipped:
            f.write("skipped_ids=" + ",".join(skipped) + "\n")
        f.write(f"duration_sec={dt:.2f}\n")

    print(f"[k=0] Fini: out={args.out_root}")

if __name__ == "__main__":
    main()

