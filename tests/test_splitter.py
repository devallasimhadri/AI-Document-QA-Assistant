
from document_loader import load_pdf
from text_splitter import split_text

text = load_pdf("documents/sample.pdf")

chunks = split_text(text)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(chunk)
