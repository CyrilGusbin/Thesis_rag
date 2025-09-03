# build_ragas_txt.py
import os
import argparse
from pathlib import Path
import chromadb
from get_embedding_function import get_embeddings

# === Dossiers source ===
verif_cysto = "output_cleaned/verification/diagnostics_cysto"
verif_histo = "output_cleaned/verification/diagnostics_histo"
concl_cysto = "output_cleaned/verification/conclusions_cysto"
concl_histo = "output_cleaned/verification/conclusions_histo"

# === Chroma ===
CHROMA_CYSTO_PATH = "chroma_dbs/chroma_exams_cysto"
CHROMA_HISTO_PATH = "chroma_dbs/chroma_exams_histo"
CHROMA_RESULTS_CYSTO = "chroma_dbs/chroma_diagnoses_cysto"
CHROMA_RESULTS_HISTO = "chroma_dbs/chroma_diagnoses_histo"

# === Sortie ===
OUTPUT_DIR = Path("benchmark_outputs/ragas_txt")

# --------- Utils ---------
def read_file(path: str) -> str:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

def get_patient_ids() -> list:
    """Récupère tous les IDs patients présents dans au moins un dossier de vérif."""
    ids = set()
    if os.path.isdir(verif_cysto):
        for f in os.listdir(verif_cysto):
            if f.endswith(".txt"):
                ids.add(f.split("_")[0])
    if os.path.isdir(verif_histo):
        for f in os.listdir(verif_histo):
            if f.endswith(".txt"):
                ids.add(f.split("_")[0])
    return sorted(ids)

def get_case_texts(patient_id: str) -> tuple[str, str, str, str]:
    """Retourne (diag_cysto, diag_histo, concl_cysto, concl_histo) pour un patient."""
    cysto_file = next((f for f in os.listdir(verif_cysto) if f.startswith(patient_id + "_")), None) if os.path.isdir(verif_cysto) else None
    histo_file = next((f for f in os.listdir(verif_histo) if f.startswith(patient_id + "_")), None) if os.path.isdir(verif_histo) else None

    diag_cysto = read_file(os.path.join(verif_cysto, cysto_file)) if cysto_file else ""
    diag_histo = read_file(os.path.join(verif_histo, histo_file)) if histo_file else ""

    # conclusions correspondantes
    concl_c = read_file(os.path.join(concl_cysto, cysto_file)) if cysto_file and os.path.isdir(concl_cysto) else ""
    concl_h = read_file(os.path.join(concl_histo, histo_file)) if histo_file and os.path.isdir(concl_histo) else ""

    return diag_cysto, diag_histo, concl_c, concl_h, cysto_file, histo_file

def ensure_clients():
    """Init Chroma clients & collections."""
    client_exams_c = chromadb.PersistentClient(path=CHROMA_CYSTO_PATH)
    client_exams_h = chromadb.PersistentClient(path=CHROMA_HISTO_PATH)
    client_diags_c = chromadb.PersistentClient(path=CHROMA_RESULTS_CYSTO)
    client_diags_h = chromadb.PersistentClient(path=CHROMA_RESULTS_HISTO)

    col_exams_c = client_exams_c.get_or_create_collection("documents")
    col_exams_h = client_exams_h.get_or_create_collection("documents")
    col_diags_c = client_diags_c.get_or_create_collection("documents")
    col_diags_h = client_diags_h.get_or_create_collection("documents")
    return col_exams_c, col_exams_h, col_diags_c, col_diags_h

def retrieve_top_contexts(query_text: str, k: int,
                          col_exams_c, col_exams_h, col_diags_c, col_diags_h):
    """Retourne une liste de contextes [(source, id, exam_text, diag_text)]."""
    if not query_text.strip():
        return []

    query_emb = get_embeddings([query_text])[0]
    contexts = []

    # CYSTO
    try:
        res_c = col_exams_c.query(query_embeddings=[query_emb], n_results=k)
        for eid, etxt in zip(res_c.get("ids", [[]])[0], res_c.get("documents", [[]])[0]):
            diag = col_diags_c.get(ids=[eid]).get("documents", [""])[0] if eid else ""
            contexts.append(("CYSTO", eid, (etxt or "").strip(), (diag or "").strip()))
    except Exception:
        pass

    # HISTO
    try:
        res_h = col_exams_h.query(query_embeddings=[query_emb], n_results=k)
        for eid, etxt in zip(res_h.get("ids", [[]])[0], res_h.get("documents", [[]])[0]):
            diag = col_diags_h.get(ids=[eid]).get("documents", [""])[0] if eid else ""
            contexts.append(("HISTO", eid, (etxt or "").strip(), (diag or "").strip()))
    except Exception:
        pass

    return contexts[: 2 * k]

def make_txt(patient_id: str,
             query_text: str,
             ground_truth: str,
             contexts: list[tuple[str, str, str, str]]) -> str:
    """Construit le contenu .txt formaté pour Ragas."""
    # Gabarit clair et découpé
    lines = []
    lines.append("========================================")
    lines.append(f"PATIENT_ID: {patient_id}")
    lines.append("========================================\n")

    lines.append("[QUESTION]")
    lines.append(query_text.strip() if query_text.strip() else "(vide)")
    lines.append("")

    lines.append("[CONTEXTS]")
    if not contexts:
        lines.append("(aucun contexte récupéré)")
    else:
        for i, (src, cid, exam, diag) in enumerate(contexts, 1):
            lines.append(f"--- Context {i} ({src}) ---")
            lines.append(f"ID: {cid}")
            lines.append(">> EXAMEN")
            lines.append(exam if exam else "(vide)")
            lines.append(">> DIAGNOSTIC_ASSOCIE")
            lines.append(diag if diag else "(vide)")
            lines.append("")
    lines.append("")

    lines.append("[GROUND_TRUTH]")
    lines.append(ground_truth.strip() if ground_truth.strip() else "(vide)")
    lines.append("")

    lines.append("[ANSWER]")
    lines.append("<< COLLER ICI LA REPONSE DU MODELE >>")
    lines.append("")

    # Rappel structure Ragas
    lines.append("----- RAGAS FIELDS HELP -----")
    lines.append("question     = contenu de [QUESTION]")
    lines.append("contexts     = liste des 'EXAMEN' (et/ou 'DIAGNOSTIC_ASSOCIE') dans [CONTEXTS]")
    lines.append("answer       = contenu de [ANSWER]")
    lines.append("ground_truth = contenu de [GROUND_TRUTH]")
    lines.append("------------------------------")

    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="Nombre de contextes par type (cysto/histo) à récupérer (par défaut 5)")
    parser.add_argument("--limit", type=int, default=0, help="Limiter au N premiers patients (0 = tous)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    col_exams_c, col_exams_h, col_diags_c, col_diags_h = ensure_clients()
    patient_ids = get_patient_ids()
    if args.limit > 0:
        patient_ids = patient_ids[: args.limit]

    if not patient_ids:
        print("Aucun patient trouvé dans les dossiers de vérification.")
        return

    for pid in patient_ids:
        diag_c, diag_h, concl_c, concl_h, cysto_file, histo_file = get_case_texts(pid)
        query_text = "\n".join([x for x in [diag_c, diag_h] if x]).strip()
        ground_truth = "\n".join([x for x in [concl_c, concl_h] if x]).strip()

        contexts = retrieve_top_contexts(
            query_text=query_text,
            k=args.k,
            col_exams_c=col_exams_c,
            col_exams_h=col_exams_h,
            col_diags_c=col_diags_c,
            col_diags_h=col_diags_h,
        )

        txt_content = make_txt(
            patient_id=pid,
            query_text=query_text,
            ground_truth=ground_truth,
            contexts=contexts
        )

        out_path = OUTPUT_DIR / f"{pid}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(txt_content)

        print(f"✅ Généré: {out_path}")

    print(f"\nTerminé. Fichiers prêts pour Ragas dans: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
