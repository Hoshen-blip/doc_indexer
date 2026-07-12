"""Deterministic fixture generation for tests and live verification.

Produces small, known-content PDF and DOCX files:
- ``build_sample_pdf`` : 2-page PDF (page 1 about photosynthesis, page 2 about
  mitochondria) supporting page-provenance verification.
- ``build_sample_docx``: ordered paragraphs with known phrases.
- ``build_no_text_pdf``: a PDF page with no extractable text layer.

Run as a script to (re)generate ``test.pdf`` and ``test.docx`` at the repo root
for the documented live-verification commands.
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# --- Known deterministic content ---------------------------------------------

PDF_PAGE1_LINES = [
    "Photosynthesis is how plants make energy from sunlight.",
    "Photosynthesis converts sunlight into chemical energy stored in glucose.",
    "Chloroplasts in plant cells capture light using the pigment chlorophyll.",
    "Water and carbon dioxide are the raw inputs of the process.",
    "Oxygen is released as a byproduct of photosynthesis.",
]

PDF_PAGE2_LINES = [
    "Mitochondria are the powerhouses of the cell.",
    "Mitochondria produce ATP through the process of cellular respiration.",
    "Cellular respiration breaks down glucose to release usable energy.",
    "The electron transport chain drives most ATP synthesis.",
    "Aerobic respiration requires oxygen to complete efficiently.",
]

DOCX_PARAGRAPHS = [
    "Introduction to Cellular Energy",
    "Photosynthesis converts sunlight into chemical energy stored in glucose.",
    "Plants use chloroplasts and chlorophyll to capture light energy.",
    "Mitochondria produce ATP through the process of cellular respiration.",
    "Together these processes power the flow of energy through living systems.",
    "Conclusion and summary of cellular energy transformations.",
]


def build_sample_pdf(path: Path) -> Path:
    """Write a deterministic 2-page PDF with an extractable text layer."""
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter

    y = height - 72
    c.setFont("Helvetica", 12)
    for line in PDF_PAGE1_LINES:
        c.drawString(72, y, line)
        y -= 20
    c.showPage()

    y = height - 72
    c.setFont("Helvetica", 12)
    for line in PDF_PAGE2_LINES:
        c.drawString(72, y, line)
        y -= 20
    c.showPage()

    c.save()
    return path


def build_no_text_pdf(path: Path) -> Path:
    """Write a single-page PDF with only a drawn rectangle (no text layer)."""
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=letter)
    c.rect(100, 100, 200, 200, fill=1)
    c.showPage()
    c.save()
    return path


def build_sample_docx(path: Path) -> Path:
    """Write a deterministic DOCX with ordered known paragraphs."""
    path = Path(path)
    doc = Document()
    for para in DOCX_PARAGRAPHS:
        doc.add_paragraph(para)
    # Add an intentionally empty paragraph to verify it is ignored.
    doc.add_paragraph("")
    doc.save(str(path))
    return path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    build_sample_pdf(root / "test.pdf")
    build_sample_docx(root / "test.docx")
    print(f"Wrote {root / 'test.pdf'} and {root / 'test.docx'}")


if __name__ == "__main__":
    main()
