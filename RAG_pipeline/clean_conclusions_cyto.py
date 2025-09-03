import os
import re

input_dirs = [
    "output/conclusions_cysto",
    "output/verification/conclusions_cysto"
]

admin_patterns = [
    r"^COPIE INTERNE.*$",
    r"^PATIENT.*$",
    r"^ID.*$",
    r"^Prélevé le.*$",
    r"^Reçu le.*$",
    r"^EXAMEN.*$",
    r"^Prescripteur.*$",
    r"^\d+\s*/\s*\d+\s*$",
    r"\* La signification des codes de prélèvements.*$",
    r"^\s*$",
    r"\(services diagnostiques -> anatomie pathologique -> documents -> nature et traitement des prélèvements non-conformes\)"
]

signatures_patterns = [
    r"\bDr\.?\s*[A-Z][A-Za-z\-\. ]+[A-Z][A-Za-z\-]+",
    r"\bPr\.?\s*[A-Z][A-Za-z\-]+",
    r"DEMOUSTIEZ",
    r"Pr I SALMON"
]

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(CONCLUSION\s*:)\s*\([^)]+\)", r"\1", text)
    for pattern in admin_patterns + signatures_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
    return text.strip()

for input_dir in input_dirs:
    if not os.path.exists(input_dir):
        print(f"Skipped folder: {input_dir}")
        continue

    if "verification" in input_dir:
        output_dir = input_dir.replace("output/verification", "output_cleaned/verification")
    else:
        output_dir = input_dir.replace("output", "output_cleaned")

    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.endswith(".txt"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            content = open(input_path, "r", encoding="utf-8").read()
            cleaned = clean_text(content)
            open(output_path, "w", encoding="utf-8").write(cleaned)
            print(f"Cleaned: {filename} → {output_path}")























