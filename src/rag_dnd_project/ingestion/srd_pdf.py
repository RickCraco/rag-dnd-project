from pathlib import Path
from pypdf import PdfReader

def clean_text(text: str) -> str:
    """Replaces special characters to return clean text"""
    cleaned = text.replace("\t\r \xa0", " ")
    cleaned = cleaned.replace("-\xad\u2010\u2011", "-")

    return cleaned


def load_spells_text(pdf_path: Path) -> str:
    """Opens SRD PDF file and cleans raw text"""
    try:
        pdf_reader = PdfReader(pdf_path)
    except FileNotFoundError:
        print(f"Error: file {pdf_path.name} not found, please make sure to download the SRD file")
        raise

    spells_pages = pdf_reader.pages[113:194]
    clean_pages = []

    for page in spells_pages:
        text = page.extract_text()
        cleaned_text = clean_text(text=text)

        rows = cleaned_text.splitlines()
        cleaned_text = "\n".join(rows[1:])

        clean_pages.append(cleaned_text)

    final_result = "\n".join(clean_pages)
    
    return final_result