import os
import re

# === Paths ===
input_dirs = [
    "output/diagnostics_histo",
    "output/verification/diagnostics_histo"
]

header_footer_patterns = [
    r"^COPIE INTERNE\s+\d{2}/\d{2}/\d{4}",
    r"^Dr\s+.*", r"^Pr\s+.*",
    r"^(HOPITAL|SERVICE|ENDOCRINOLOGIE|CHIRURGIE|BORDET).*",
    r"^(Rue|Avenue|Bd|Boulevard|Impasse|Place).*",
    r"^\d{4,5}\s+[A-ZÉÈÊ\s\-']+$",
    r"^PATIENT\s*:.*", r"^Date de naissance\s*:.*",
    r"^ID\s*:.*", r"^Réf\. Externe\s*:.*",
    r"^Prélevé le.*", r"^Reçu le.*",
    r"^EXAMEN\s*:.*", r"^Prescripteur\s*:.*",
    r"^\d+\s*/\s*\d+\s*$", r"^\d+$",
    r"^Centre d’Anatomie.*", r"^Directrice de Service.*",
    r"^Equipe Médicale.*", r"^Consultant.*",
    r"^Secrétariat.*", r"^T\. \+32.*",
    r"^\+32\s\(0\)\d.*", r"^[\w\.\-]+@[\w\.\-]+",
    r"^Pathologique H\.U\.B\.*$", r".*Pathologique\s+H\.?U\.?B\.?.*",
    r"^Mijlemeerschstraat.*", r"^Mme\s+.*", r"^\s*$"
]

orphans_patterns = [
    r"^\s*(ANNE|JOSE|MICHEL|MARIA|GIUSEPPE|CHRISTIANE|BERNARD|HL|JB|SOM|VM|MDA|MS|Eycken)\s*$",
    r"^\s*HL\s*$"
]

signature_patterns = [
    r"\(Dr\.?\s+[^\(\)&]+?\s*&\s*Dr\.?\s+[^\(\)]+\)",
    r"\(Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\-]+\s*(?:&|-)?\s*Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\-]+\)",
    r"\(Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\s\-&]+?\)",
    r"\(Pr\s+[A-ZÉÈÊÙÛÂÎÔ][^\)]+\)", r"\(\s*[-–]\s*Pr\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\-]+\)",
    r"Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\-]+\s+Q\.?", r"Dr\.?\s+Fontanges",
    r"Dr\.?\s+[A-Z]\.\s+[A-Z][a-zA-Z’\-]+",
    r"\(.*?le \d{2}/\d{2}/\d{4}\)", r"\(.*?le\s+/\d{4}\)",
    r"Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\-]+\s+[A-Z]\.?",
    r"Dr\.?\s+[A-ZÉÈÊÙÛÂÎÔ][a-zA-Z’\s\-]+VAN\s+EYCKEN",
    r"\(Dr\s+[^\(\),]+,\s+Dr\s+[^\(\),]+\s+et\s+Dr\s+[^\(\)]+\)",
    r"\(Dr\s+[^\(\)]+?\s+et\s+Dr\s+[^\(\)]+\)"
]

date_patterns = [
    (r"\d{2}/\d{2}/\d{5,}", lambda m: m.group(0)[:10])
]

date_redundancy_pattern = re.compile(r"(Prélevé le \d{2}/\d{2}/\d{4}, reçu le \d{2}/\d{2}/\d{4})")

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in header_footer_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    for pattern in orphans_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    for pattern in signature_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    for pattern, repl in date_patterns:
        text = re.sub(pattern, repl, text)
    text = date_redundancy_pattern.sub("", text)

    text = re.sub(r"(\w):(\w)", r"\1: \2", text)
    text = re.sub(r"([a-z])(\n)([A-Z])", r"\1\n\n\3", text)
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







