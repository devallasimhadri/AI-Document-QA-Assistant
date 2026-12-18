
import re
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "Simhadri_CV.pdf"

SECTION_HEADINGS = [
    "Summary",
    "Education",
    "Experience",
    "Projects",
    "Technical Skills",
    "Certifications",
    "Achievement",
]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def extract_pdf_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    page_texts = []

    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            page_texts.append(text)

    if not page_texts:
        raise ValueError("No readable text found in PDF.")

    return "\n".join(page_texts)


def split_into_sections(text):
    heading_pattern = re.compile(
        r"(?m)^\s*("
        + "|".join(re.escape(h) for h in SECTION_HEADINGS)
        + r")\s*$"
    )

    matches = list(heading_pattern.finditer(text))

    if not matches:
        raise ValueError("No section headings detected.")

    sections = []

    preamble = text[:matches[0].start()].strip()

    if preamble:
        sections.append(("Header / Contact", preamble))

    for index, match in enumerate(matches):
        heading = match.group(1).strip()

        start = match.end()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        section_content = text[start:end].strip()

        sections.append((heading, section_content))

    return sections



def section_aware_chunks(sections):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []

    for section_name, section_text in sections:

        # Split only the section content, not its heading.
        content_document = Document(
            page_content=section_text,
            metadata={
                "source": PDF_PATH.name,
                "section": section_name,
            },
        )

        split_parts = splitter.split_documents(
            [content_document]
        )

        for part in split_parts:

            # Add the section heading to every chunk.
            part.page_content = (
                f"Section: {section_name}\n"
                f"{part.page_content}"
            )

            part.metadata["source"] = PDF_PATH.name
            part.metadata["section"] = section_name

            chunks.append(part)

    return chunks



def main():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Resume PDF not found: {PDF_PATH}"
        )

    text = extract_pdf_text(PDF_PATH)

    sections = split_into_sections(text)

    chunks = section_aware_chunks(sections)

    print("\n===== DETECTED SECTIONS =====")

    for number, (heading, content) in enumerate(
        sections, start=1
    ):
        print(
            f"{number}. {heading} "
            f"({len(content)} characters)"
        )

    print("\n===== SECTION-AWARE CHUNK PREVIEW =====")

    for number, chunk in enumerate(chunks, start=1):

        print("\n" + "=" * 70)

        print(
            f"Chunk {number} | "
            f"Section: {chunk.metadata['section']} | "
            f"Length: {len(chunk.page_content)}"
        )

        print("-" * 70)

        print(chunk.page_content)

    print("\n===== SUMMARY =====")

    print(f"Total sections: {len(sections)}")
    print(f"Total chunks: {len(chunks)}")

    print("Existing ChromaDB was not modified.")


if __name__ == "__main__":
    main()
