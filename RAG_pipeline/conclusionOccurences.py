import os
import fitz  # PyMuPDF
import re  # Regular expressions

# Path to the main directory containing subdirectories
base_dir = "protocoles"

right=True

# Iterate over subdirectories
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)

    # Check if it's a directory
    if os.path.isdir(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith(".pdf"):
                file_path = os.path.join(folder_path, file)

                # Open the PDF and extract text
                with fitz.open(file_path) as doc:
                    text = "\n".join([page.get_text() for page in doc])

                # Count occurrences of "CONCLUSION" in uppercase only
                count = len(re.findall(r"\bCONCLUSION\b", text))

                # Check the condition
                if count != 1:
                    print(f"WARNING: '{file}' in '{folder}' contains 'CONCLUSION' {count} times")
                    right=False
if right:
    print("Everything's right")
