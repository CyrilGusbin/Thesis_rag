import os
import re

# === Paths ===
input_dirs = [
    "output/diagnostics_cysto",
    "output/verification/diagnostics_cysto"
]

artefact_patterns = [
    r"^COPIE INTERNE\s+\d{2}/\d{2}/\d{4}",
    r"^Dr\s+.*",
    r"^Pr\s+.*",
    r"^(HOPITAL|CLINIQUE|CHU|INSTITUT|CENTRE|SERVICE|UNITÉ|IMAGERIE|SECRÉTARIAT).*",
    r"^(Rue|Avenue|Bd|Boulevard|Impasse|Place).*",
    r"^Mijlemeerschstraat.*",
    r"^1090\s+JETTE$", r"^RUE DE L'HEROISME, 22$",
    r"^Centre d’Anatomie.*", r"^Pathologique H\.U\.B.*",
    r"^Directrice de Service.*", r"^Equipe Médicale.*",
    r"^Consultant.*", r"^Mme\s+.*",
    r"^T\.?\s*\+?\d+.*", r"^\+?\d+.*",
    r"^[\w\.-]+@[\w\.-]+", r"^PATIENT\s*:.*",
    r"^Date de naissance\s*:.*", r"^ID\s*:.*",
    r"^Réf\. Externe\s*:.*", r"^Prélevé le.*",
    r"^Reçu le.*", r"^EXAMEN\s*:.*",
    r"^Prescripteur\s*:.*", r"^\d+\s*/\s*\d+\s*$",
    r"^\d+$", r"^\s*$",
    r"\(.*?le\s+\d{2}/\d{2}/\d{4}\)", r"\(.*?le\s+/\d{4}\)",
    r"\d{2}/\d{2}/\d{5,}"
]

orphans_pattern = re.compile(r"^\s*(ANNE|JOSE|MICHEL|MARIA|GIUSEPPE|CHRISTIANE|BERNARD|NILOUFAR)\s*$", re.MULTILINE)

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in artefact_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    text = orphans_pattern.sub("", text)
    text = text.replace("Pathologique H.U.B.", "")
    text = re.sub(r"(\w):(\w)", r"\1: \2", text)
    text = re.sub(r"([a-z])\n([A-Z])", r"\1\n\n\2", text)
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
            with open(input_path, "r", encoding="utf-8") as f:
                content = f.read()
            cleaned = clean_text(content)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(cleaned)
            print(f"Cleaned: {filename} → {output_path}")























