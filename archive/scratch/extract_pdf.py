jbn import sys
from pdfminer.high_level import extract_text
pdf_path = r'C:\\Users\\advis\\Documents\\btc-forensics\\execution_gnn.pdf'
text = extract_text(pdf_path)
print(text[:2000])

