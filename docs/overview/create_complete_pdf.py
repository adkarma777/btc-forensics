# -*- coding: utf-8 -*-
"""Generate a PDF from the project documentation markdown using fpdf2.

This script avoids the heavy dependencies of WeasyPrint and works on a plain
Python installation (fpdf2 is pure‑Python). It reads the markdown file,
converts headings, tables and code blocks to simple PDF formatting, and writes
the output to ``BTxC_Forensix_Complete_Documentation.pdf``.

Install the required package with::

    pip install fpdf2 markdown
"""

import pathlib
import sys

try:
    import markdown
    from fpdf import FPDF
except ImportError as e:
    sys.stderr.write("Missing required packages. Install with 'pip install fpdf2 markdown'\n")
    raise e

BASE_DIR = pathlib.Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "BTxC_Forensix_Complete_Documentation.md"
PDF_PATH = BASE_DIR / "BTxC_Forensix_Complete_Documentation.pdf"

if not MD_PATH.is_file():
    sys.stderr.write(f"Markdown source not found: {MD_PATH}\n")
    sys.exit(1)

with MD_PATH.open(encoding="utf-8") as f:
    md_text = f.read()

import re

# Convert markdown to HTML (which fpdf can parse simple tags).
html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "codehilite", "toc"])
# Strip HTML tags to get plain text.
plain_text = re.sub(r'<[^>]+>', '', html)
# Replace common non‑ASCII punctuation with ASCII equivalents and remove any remaining non‑ASCII characters.
plain_text = plain_text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
plain_text = re.sub(r"[\u2018\u2019\u201c\u201d]", "'", plain_text)
plain_text = re.sub(r"[^\x00-\x7F]", "", plain_text)

pdf = PDF()
# Write the cleaned plain text line by line.
for line in plain_text.splitlines():
    pdf.multi_cell(0, 5, line)

pdf.output(str(PDF_PATH))
print(f"PDF generated at {PDF_PATH}")


from fpdf import FPDF, HTMLMixin

class PDF(FPDF, HTMLMixin):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.add_page()
        self.set_auto_page_break(auto=True, margin=15)
        self.set_font("Helvetica", size=11)



pdf = PDF()
# fpdf2 provides write_html which understands a subset of HTML tags.
pdf.write_html(html)

pdf.output(str(PDF_PATH))
print(f"PDF generated at {PDF_PATH}")
