# benchmark.py
import random
import os
import time
import json
import csv
import requests
import argparse
import chromadb
import sacrebleu
from rouge_score import rouge_scorer
from get_embedding_function import get_embeddings

# =========================
# === Config / files ===
# =========================
verif_cysto = "output_cleaned/verification/diagnostics_cysto"
verif_histo = "output_cleaned/verification/diagnostics_histo"
concl_cysto = "output_cleaned/verification/conclusions_cysto"
concl_histo = "output_cleaned/verification/conclusions_histo"

log_path = "benchmark_outputs/benchmark_logs.txt"
responses_root = "benchmark_outputs"
ragas_dir = "benchmark_outputs/ragas_txt"           
ragas_jsonl_root = "benchmark_outputs/ragas_jsonl"  
scores_csv = "benchmark_outputs/scores_bleu_rouge.csv"

CHROMA_CYSTO_PATH = "chroma_dbs/chroma_exams_cysto"
CHROMA_HISTO_PATH = "chroma_dbs/chroma_exams_histo"
CHROMA_RESULTS_CYSTO = "chroma_dbs/chroma_diagnoses_cysto"
CHROMA_RESULTS_HISTO = "chroma_dbs/chroma_diagnoses_histo"

# ======================
# === Featherless API ==
# ======================
FEATHERLESS_API_KEY = os.getenv("FEATHERLESS_API_KEY", "")
FEATHERLESS_MODEL_MED = "Intelligent-Internet/II-Medical-8B"
FEATHERLESS_MODEL_GEN = "Qwen/Qwen3-8B"

# ==============
# === Prompt ===
# ==============
PROMPT_TEMPLATE = """
## Rôle
Expert en cytologie et histologie.

## Tâche
Établir un diagnostic précis pour un nouveau cas, en vous appuyant sur des cas similaires passés.

## Cas actuel
{query}

## Exemples pertinents
{bloc_documents}

## Diagnostic
Proposez un diagnostic bref, en français, sous forme de liste à puces.
Commencez par : "Voici mon diagnostic :"
""".strip()

STOP_SEQUENCES = ["\n\n", "##", "Examen", "Cas actuel"]

# ===========================
# === Clients ChromaDB ======
# ===========================
client_cysto_exams = chromadb.PersistentClient(path=CHROMA_CYSTO_PATH)
client_histo_exams = chromadb.PersistentClient(path=CHROMA_HISTO_PATH)
client_cysto_results = chromadb.PersistentClient(path=CHROMA_RESULTS_CYSTO)
client_histo_results = chromadb.PersistentClient(path=CHROMA_RESULTS_HISTO)

collection_cysto_exams = client_cysto_exams.get_or_create_collection("documents")
collection_histo_exams = client_histo_exams.get_or_create_collection("documents")
collection_cysto_results = client_cysto_results.get_or_create_collection("documents")
collection_histo_results = client_histo_results.get_or_create_collection("documents")

# ========================
# === Helpers fichiers ===
# ========================
def read_file(path):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

def find_first_with_prefix(folder, prefix):
    """Retourne le premier fichier dans folder qui commence par prefix + '_' ou None."""
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.startswith(prefix + "_") and f.endswith(".txt"):
            return f
    return None

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

# ========================
# === model call =======
# ========================
def generate_response_featherless(prompt: str, model: str,
                                  max_retries: int = 4,
                                  base_delay: float = 1.5,
                                  timeout_s: int = 180) -> str:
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
        "max_tokens": 200,
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": 0,
        "min_p": 0,
        "repetition_penalty": 1.2,
        "enable_thinking": True,
        "stop": STOP_SEQUENCES
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
            status = resp.status_code
            if status == 200:
                data = resp.json()
                return data.get("choices", [{}])[0].get("text", "").strip()

            if status in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    delay = float(retry_after)
                else:
                    # backoff exponentiel + jitter
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                print(f"Featherless {model} a renvoyé {status}. Tentative {attempt}/{max_retries}. "
                      f"Attente {delay:.1f}s avant retry.")
                time.sleep(delay)
                continue

            print(f"Erreur API Featherless ({model}): {status} {resp.text[:500]}")
            return "[Erreur de génération]"

        except requests.Timeout as e:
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

# ============================
# === Prompt build ===
# ============================
def build_prompt(query_text: str, contexts_blocks: str) -> str:
    prompt = PROMPT_TEMPLATE.format(
        query=query_text.strip(),
        bloc_documents=contexts_blocks.strip(),
    )
    prompt += "\n\nVoici mon diagnostic :\n- "
    return prompt

def retrieve_contexts(query_text: str, k_per_modality: int = 1):
    """
    Retourne:
      contexts: liste de dicts [{"source": "CYSTO"/"HISTO", "id": id, "exam": text, "diag": diag_text}, ...]
      contexts_block: string prêt à injecter dans le prompt
    """
    contexts = []
    contexts_block = ""

    if not query_text.strip():
        return contexts, contexts_block

    query_embedding = get_embeddings([query_text])[0]

    # CYSTO
    results_cysto = collection_cysto_exams.query(query_embeddings=[query_embedding], n_results=k_per_modality)
    if results_cysto and results_cysto.get("ids"):
        for exam_id, exam_text in zip(results_cysto["ids"][0], results_cysto["documents"][0]):
            diag_docs = collection_cysto_results.get(ids=[exam_id]).get("documents", [""])
            diag_text = (diag_docs[0] or "").strip()
            exam_text = (exam_text or "").strip()
            contexts.append({"source": "CYSTO", "id": exam_id, "exam": exam_text, "diag": diag_text})
            contexts_block += f"---\nExamen CYSTO similaire ({exam_id}):\n{exam_text}\n\nDiagnostic CYSTO similaire :\n{diag_text}\n\n"

    # HISTO
    results_histo = collection_histo_exams.query(query_embeddings=[query_embedding], n_results=k_per_modality)
    if results_histo and results_histo.get("ids"):
        for exam_id, exam_text in zip(results_histo["ids"][0], results_histo["documents"][0]):
            diag_docs = collection_histo_results.get(ids=[exam_id]).get("documents", [""])
            diag_text = (diag_docs[0] or "").strip()
            exam_text = (exam_text or "").strip()
            contexts.append({"source": "HISTO", "id": exam_id, "exam": exam_text, "diag": diag_text})
            contexts_block += f"---\nExamen HISTO similaire ({exam_id}):\n{exam_text}\n\nDiagnostic HISTO similaire :\n{diag_text}\n\n"

    return contexts, contexts_block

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
def write_ragas_txt(patient_id: str, question: str, contexts: list, ground_truth: str, answer: str):
    """
    Ecrit un fichier texte RAGAS-ready (humain), avec EXACTEMENT les contextes utilisés pour la génération.
    """
    ensure_dir(ragas_dir)
    path = os.path.join(ragas_dir, f"{patient_id}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"PATIENT_ID: {patient_id}\n\n")
        f.write("[QUESTION]\n")
        f.write(question.strip() if question.strip() else "(vide)")
        f.write("\n\n[CONTEXTS]\n")
        if not contexts:
            f.write("(aucun contexte récupéré)\n")
        else:
            for i, ctx in enumerate(contexts, 1):
                f.write(f"--- Context {i} ({ctx['source']}) | ID={ctx['id']}\n")
                f.write(">> EXAMEN\n")
                f.write((ctx["exam"] or "").strip() + "\n\n")
                f.write(">> DIAGNOSTIC_ASSOCIE\n")
                f.write((ctx["diag"] or "").strip() + "\n\n")
        f.write("[GROUND_TRUTH]\n")
        f.write(ground_truth.strip() if ground_truth.strip() else "(vide)")
        f.write("\n\n[ANSWER]\n")
        f.write(answer.strip() if answer.strip() else "(vide)")
        f.write("\n")
    return path

def to_ragas_context_strings(ctx_list):
    """
    Convertit la liste de dicts contexts -> liste[str] pour JSONL RAGAS.
    Chaque entrée regroupe examen + diagnostic associé.
    """
    blocks = []
    for ctx in ctx_list:
        source = ctx.get("source", "?")
        cid = ctx.get("id", "?")
        exam = (ctx.get("exam") or "").strip()
        diag = (ctx.get("diag") or "").strip()
        block = f"[{source} | id={cid}]\nEXAMEN:\n{exam}\n\nDIAGNOSTIC_ASSOCIE:\n{diag}"
        blocks.append(block)
    return blocks

# ==========================
# === Patient processing ===
# ==========================
def process_patient(patient_id: str, out_file, model_name: str, k_per_modality: int = 1):
    # Récup diagnostics (query) + conclusions (référence)
    cysto_file = find_first_with_prefix(verif_cysto, patient_id)
    histo_file = find_first_with_prefix(verif_histo, patient_id)

    query_text = (read_file(os.path.join(verif_cysto, cysto_file)) if cysto_file else "") + "\n" + \
                 (read_file(os.path.join(verif_histo, histo_file)) if histo_file else "")
    query_text = query_text.strip()

    concl_text = (read_file(os.path.join(concl_cysto, cysto_file)) if cysto_file else "") + "\n" + \
                 (read_file(os.path.join(concl_histo, histo_file)) if histo_file else "")
    concl_text = concl_text.strip()

    if not query_text:
        return False, None, None, None, None, None  # rien à diagnostiquer

    # Récup des contextes EXACTEMENT utilisés pour la génération
    contexts, contexts_block = retrieve_contexts(query_text, k_per_modality=k_per_modality)

    # Build prompt & call model
    prompt = build_prompt(query_text, contexts_block)
    response = generate_response_featherless(prompt, model_name)

    # Log
    out_file.write(f"=== Patient {patient_id} ===\n\n")
    out_file.write("=== PROMPT ===\n\n" + prompt.strip() + "\n\n")
    out_file.write("=== RÉPONSE GÉNÉRÉE ===\n\n" + (response if response else "[Aucune réponse générée]") + "\n\n")

    # Sauvegarde réponse brute
    label = model_name.split("/")[-1]
    response_dir = f"{responses_root}/responses_{label}_base"
    ensure_dir(response_dir)
    with open(os.path.join(response_dir, f"{patient_id}.txt"), "w", encoding="utf-8") as f:
        f.write(response)

    # RAGAS TXT pour audit
    write_ragas_txt(
        patient_id=patient_id,
        question=query_text,
        contexts=contexts,
        ground_truth=concl_text,
        answer=response
    )

    # Scores
    bleu = compute_bleu(concl_text, response)
    rouge_l = compute_rouge_l(concl_text, response)

    # Contexte format JSONL
    ragas_context_list = to_ragas_context_strings(contexts)
    return True, bleu, rouge_l, query_text, concl_text, (ragas_context_list, response)

# ==========================
# === Run combinaisons =====
# ==========================
def run_combination(model_label: str, k_per_modality: int = 1):
    model = FEATHERLESS_MODEL_MED if model_label == "medical" else FEATHERLESS_MODEL_GEN
    output_file_path = f"{responses_root}/benchmark_{model_label}_base.txt"

    # Collecte des patients depuis les dossiers de vérif
    all_files = []
    if os.path.isdir(verif_cysto):
        all_files += [f for f in os.listdir(verif_cysto) if f.endswith(".txt")]
    if os.path.isdir(verif_histo):
        all_files += [f for f in os.listdir(verif_histo) if f.endswith(".txt")]
    patient_ids = sorted(set(f.split("_")[0] for f in all_files))

    total_patients = 0
    skipped_patients = 0
    skipped_list = []
    start_time = time.time()

    # Prépare JSONL RAGAS
    ensure_dir(ragas_jsonl_root)
    ragas_jsonl_path = os.path.join(ragas_jsonl_root, f"bench_{model_label}_k{k_per_modality}.jsonl")
    # Ré-écrit à chaque run
    with open(ragas_jsonl_path, "w", encoding="utf-8") as jf:
        pass

    # CSV scores (append / create header if not exists)
    os.makedirs(os.path.dirname(scores_csv), exist_ok=True)
    new_file = not os.path.exists(scores_csv)
    with open(scores_csv, "a", newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf, delimiter=";")
        if new_file:
            writer.writerow(["patient_id", "model", "k_per_modality", "BLEU", "ROUGE-L"])

        with open(output_file_path, "w", encoding="utf-8") as out_file, \
             open(ragas_jsonl_path, "a", encoding="utf-8") as ragas_jf:

            for patient_id in patient_ids:
                print(f"Traitement de {patient_id} ({model_label}, base, k={k_per_modality})")
                ok, bleu, rouge_l, query_text, ground_truth_text, ctx_ans = process_patient(
                    patient_id, out_file, model, k_per_modality
                )

                if not ok:
                    skipped_patients += 1
                    skipped_list.append(patient_id)
                    continue

                total_patients += 1
                writer.writerow([patient_id, model, k_per_modality, f"{bleu:.4f}", f"{rouge_l:.4f}"])

                # Ecrit la ligne JSONL (question, contexts[], answer, ground_truth) EXACTEMENT utilisés
                contexts_list, answer_text = ctx_ans
                record = {
                    "question": query_text,
                    "contexts": contexts_list,                  # liste[str]
                    "answer": answer_text or "",
                    "ground_truth": ground_truth_text or ""     # nouveau champ
                }
                ragas_jf.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_time = time.time() - start_time
    avg_time = total_time / total_patients if total_patients > 0 else 0

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== Résumé : {model_label} / base (k={k_per_modality}) ===\n")
        log.write(f"Patients traités : {total_patients}\n")
        log.write(f"Patients ignorés : {skipped_patients}\n")
        log.write(f"Temps total : {total_time:.2f} sec\n")
        log.write(f"Temps moyen : {avg_time:.2f} sec/patient\n")
        if skipped_list:
            log.write("Patients ignorés :\n" + "\n".join(skipped_list) + "\n")
        log.write(f"RAGAS JSONL : {ragas_jsonl_path}\n")

    print(f"Terminé ({model_label}, base, k={k_per_modality}) → {output_file_path}")
    print(f"JSONL RAGAS écrit : {ragas_jsonl_path}")

# =============
# === main ====
# =============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["medical", "general"], default="medical", help="Type de modèle à utiliser")
    parser.add_argument("--k", type=int, default=1, help="Nombre de contextes par modalité (CYSTO/HISTO)")
    parser.add_argument("--all", action="store_true", help="Exécute medical et general")
    args = parser.parse_args()

    if args.all:
        for model_label in ["medical", "general"]:
            run_combination(model_label, k_per_modality=args.k)
    else:
        run_combination(args.model, k_per_modality=args.k)

if __name__ == "__main__":
    main()















