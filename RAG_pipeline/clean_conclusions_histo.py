import os
import re

input_dirs = [
    "output/conclusions_histo",
    "output/verification/conclusions_histo"
]

output_base = "output_cleaned"

patterns = [
    r"^CONCLUSION\s*:\s*\(.*?\)\s*",
    r"^.*Dr\..*Pr.*$",
    r"^.*Pr\s+.*$",
    r"^Dr\s+[A-Z\-\.]+\s+[A-Z\-]+$",
    r"^Suite de l’examen N°.*$",
    r"^\d+\s*/\s*\d+\s*$",
    r"^\s*$",
]

extra_signature_patterns = [
    r"Dr\.?\s+[A-Z]\.\s+[A-ZÉÈÊÙÛÂÎÔ\-']+(?:\s+Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ\-\.]+\s+[A-ZÉÈÊÙÛÂÎÔ\-']+)+",
    r"Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ\-\.]+\s+[A-ZÉÈÊÙÛÂÎÔ\-']+",
    r"Dr\.[A-Z]\.[A-ZÉÈÊÙÛÂÎÔ\-']+",
    r"Dr\s+[A-ZÉÈÊÙÛÂÎÔ\-]+\s+[A-ZÉÈÊÙÛÂÎÔ\-']+",
    r"^DEMOUSTIEZ\s*$",
    r"^EYCKEN\s*$",
    r"Dr\.?\.?\s*[A-Z]\.\s?[A-ZÉÈÊÙÛÂÎÔ\-']+",
    r"Dr\.C ROYER",
    r"\bEYCKEN\b",
]

def cut_after_footer(text):
    return text.split("COPIE INTERNE")[0].strip()

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = cut_after_footer(text)
    for pattern in patterns + extra_signature_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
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





