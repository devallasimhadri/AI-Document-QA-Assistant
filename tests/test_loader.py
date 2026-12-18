
from document_loader import load_pdf

pdf_text = load_pdf("documents/sample.pdf")

print("PDF TEXT:")
print(pdf_text[:2000])

print("\nTotal characters:", len(pdf_text))
