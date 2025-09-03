import argparse
import os
import shutil
import chromadb
import hashlib
from get_embedding_function import get_embeddings

# === ChromaDB paths ===
CHROMA_BASE = "chroma_dbs"
DB_PATHS = {
    "chroma_exams_cysto": "output_cleaned/diagnostics_cysto",
    "chroma_exams_histo": "output_cleaned/diagnostics_histo",
    "chroma_diagnoses_cysto": "output_cleaned/conclusions_cysto",
    "chroma_diagnoses_histo": "output_cleaned/conclusions_histo",
}

# === Load documents ===
def load_documents(folder):
    documents = []
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            path = os.path.join(folder, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    documents.append({
                        "id": filename,
                        "content": content
                    })
    return documents

# === Add to Chroma ===
def add_to_chroma(docs, chroma_path):
    client = chromadb.PersistentClient(path=os.path.join(CHROMA_BASE, chroma_path))
    collection = client.get_or_create_collection("documents")

    existing = set(collection.get(include=[])["ids"])
    new_docs = [d for d in docs if d["id"] not in existing]

    if new_docs:
        print(f"→ Adding {len(new_docs)} new docs to {chroma_path}")
        ids = [d["id"] for d in new_docs]
        contents = [d["content"] for d in new_docs]
        embeddings = get_embeddings(contents)
        collection.add(documents=contents, ids=ids, embeddings=embeddings)
        print(f"✔️ Added to {chroma_path}")
    else:
        print(f"✔️ No new docs to add to {chroma_path}")

# === Clear Chroma ===
def clear_database():
    if os.path.exists(CHROMA_BASE):
        shutil.rmtree(CHROMA_BASE)
        print(f"🧹 Cleared {CHROMA_BASE}")

# === Main ===
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset all ChromaDBs")
    args = parser.parse_args()

    if args.reset:
        clear_database()

    for db_name, folder in DB_PATHS.items():
        if not os.path.exists(folder):
            print(f"❌ Skipped (not found): {folder}")
            continue
        docs = load_documents(folder)
        print(f"📂 {folder} → {len(docs)} docs loaded")
        add_to_chroma(docs, db_name)

if __name__ == "__main__":
    main()
