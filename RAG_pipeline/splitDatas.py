import os
import fitz  # PyMuPDF
import re
from pathlib import Path
import shutil

# === Configuration ===
reset_output = True  # Mettre True pour réinitialiser complètement output/

# === Define paths ===
base_dir = "protocoles"
output_dir = "output"
subdirs = [
    "diagnostics_cysto", "diagnostics_histo",
    "conclusions_cysto", "conclusions_histo",
    "verification/diagnostics_cysto", "verification/diagnostics_histo",
    "verification/conclusions_cysto", "verification/conclusions_histo"
]

# === Reset output directory if needed ===
if reset_output and os.path.exists(output_dir):
    print(f"⚠️ Suppression complète de '{output_dir}'...")
    shutil.rmtree(output_dir)

# === Ensure output directories exist ===
for subdir in subdirs:
    os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)

# === List all files (with parent folder) ===
all_files = []
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)
    if os.path.isdir(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith(".pdf"):
                all_files.append((folder, os.path.join(folder_path, file)))

# === Sort files by name (keep folder info) ===
all_files.sort(key=lambda x: (x[0], x[1]))

# === Select last 10 for verification ===
verification_files = set(fpath for _, fpath in all_files[-10:])

# === Process each file ===
for folder, file_path in all_files:
    file_name = os.path.basename(file_path)
    match = re.match(r"(\d{2}[CH]\d+).pdf", file_name)

    if not match:
        print(f"Skipping unrecognized file: {file_name}")
        continue

    patient_id = match.group(1)
    category = "cysto" if "C" in patient_id else "histo"

    with fitz.open(file_path) as doc:
        text = "\n".join([page.get_text("text") for page in doc])

    # Find the split point
    match = re.search(r"\bCONCLUSION\b", text, re.IGNORECASE)
    if match:
        split_index = match.start()
        diagnostics_text = text[:split_index].strip()
        conclusions_text = text[split_index:].strip()
    else:
        print(f"WARNING: 'CONCLUSION' not found in '{file_name}', saving all as diagnostics.")
        diagnostics_text = text.strip()
        conclusions_text = ""

    # Determine target folder
    prefix = "verification/" if file_path in verification_files else ""

    # Build filenames
    filename_base = f"{folder}_{patient_id}"

    # Save diagnostics
    diag_path = os.path.join(output_dir, f"{prefix}diagnostics_{category}", f"{filename_base}.txt")
    Path(diag_path).write_text(diagnostics_text, encoding="utf-8")

    # Save conclusions
    conc_path = os.path.join(output_dir, f"{prefix}conclusions_{category}", f"{filename_base}.txt")
    Path(conc_path).write_text(conclusions_text, encoding="utf-8")

    print(f"✅ Processed {file_name}: saved to {diag_path} and {conc_path}")



