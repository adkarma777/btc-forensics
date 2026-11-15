import sys
from pdfminer.high_level import extract_text
pdf_path = r'C:\\Users\\advis\\Documents\\btc-forensics\\execution_gnn.pdf'
text = extract_text(pdf_path)
with open(r'C:\\Users\\advis\\Documents\\btc-forensics\\scratch\\execution_gnn_text.txt','w',encoding='utf-8') as f:
    f.write(text)
print('extracted')

