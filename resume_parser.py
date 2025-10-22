import fitz  # PyMuPDF


def extract_text(pdf_file):
    """Extracts text content from uploaded resume PDF."""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        text = ""
        for page in doc:
            text += page.get_text("text")
    return text
