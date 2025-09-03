import os
import sacrebleu
import pandas as pd
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
import nltk

# === Téléchargement du tokenizer nécessaire pour METEOR ===
nltk.download('punkt_tab')

# === Dossiers de référence ===
verif_cysto = "output_cleaned/verification/diagnostics_cysto"
verif_histo = "output_cleaned/verification/diagnostics_histo"

def read_file(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

def get_reference(patient_id):
    cysto_file = next((f for f in os.listdir(verif_cysto) if f.startswith(patient_id + "_")), None)
    histo_file = next((f for f in os.listdir(verif_histo) if f.startswith(patient_id + "_")), None)
    cysto_text = read_file(os.path.join(verif_cysto, cysto_file)) if cysto_file else ""
    histo_text = read_file(os.path.join(verif_histo, histo_file)) if histo_file else ""
    return f"{cysto_text}\n{histo_text}".strip()

def compute_bleu(reference, hypothesis):
    if not reference or not hypothesis:
        return 0.0
    bleu = sacrebleu.corpus_bleu([hypothesis], [[reference]])
    return bleu.score

def compute_rouge(reference, hypothesis):
    if not reference or not hypothesis:
        return 0.0
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return scores['rougeL'].fmeasure * 100  # Pourcentage

def compute_meteor(reference, hypothesis):
    if not reference or not hypothesis:
        return 0.0
    reference_tokens = word_tokenize(reference)
    hypothesis_tokens = word_tokenize(hypothesis)
    return meteor_score([reference_tokens], hypothesis_tokens) * 100

# === Dossiers de réponses ===
response_dirs = [
    d for d in os.listdir("benchmark_outputs")
    if d.startswith("responses_") and os.path.isdir(os.path.join("benchmark_outputs", d))
]

# === Collecte des identifiants patients ===
all_patient_ids = set()
for d in response_dirs:
    for f in os.listdir(os.path.join("benchmark_outputs", d)):
        if f.endswith(".txt"):
            all_patient_ids.add(f.split(".")[0])
all_patient_ids = sorted(all_patient_ids)

# === Calcul des scores ===
data = []
for patient_id in all_patient_ids:
    reference = get_reference(patient_id)
    row = {"Patient ID": patient_id}
    for response_dir in response_dirs:
        label = response_dir.replace("responses_", "")
        response_path = os.path.join("benchmark_outputs", response_dir, f"{patient_id}.txt")
        hypothesis = read_file(response_path)
        bleu = compute_bleu(reference, hypothesis)
        rouge = compute_rouge(reference, hypothesis)
        meteor = compute_meteor(reference, hypothesis)
        row[f"BLEU ({label})"] = bleu
        row[f"ROUGE-L ({label})"] = rouge
        row[f"METEOR ({label})"] = meteor
    data.append(row)

# === Export CSV ===
df = pd.DataFrame(data)
print(df)

os.makedirs("benchmark_outputs", exist_ok=True)
df.to_csv("benchmark_outputs/bleu_rouge_meteor_scores_all.csv", index=False)
print("Scores BLEU, ROUGE-L et METEOR enregistrés dans benchmark_outputs/bleu_rouge_meteor_scores_all.csv")

