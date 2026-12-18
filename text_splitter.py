
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

SECTION_HEADINGS = [
    "Summary",
    "Education",
    "Experience",
    "Projects",
    "Technical Skills",
    "Certifications",
    "Achievement",
]


def split_documents(documents, section_aware=False):

    if section_aware:
        return split_into_sections(documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    return splitter.split_documents(documents)


def split_into_sections(documents):

    full_text = "\n".join(
        document.page_content
        for document in documents
    )

    heading_pattern = re.compile(
        r"(?m)^\s*("
        + "|".join(re.escape(h) for h in SECTION_HEADINGS)
        + r")\s*$"
    )

    matches = list(heading_pattern.finditer(full_text))

    if not matches:
        raise ValueError(
            "No resume section headings detected."
        )

    sections = []

    preamble = full_text[:matches[0].start()].strip()

    if preamble:
        sections.append(
            ("Header / Contact", preamble)
        )

    for index, match in enumerate(matches):

        heading = match.group(1).strip()

        start = match.end()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(full_text)
        )

        section_content = full_text[start:end].strip()

        sections.append(
            (heading, section_content)
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []

    for section_name, section_text in sections:

        section_document = Document(
            page_content=section_text,
            metadata={
                "source": documents[0].metadata.get("source"),
                "section": section_name,
            },
        )

        section_chunks = splitter.split_documents(
            [section_document]
        )

        for chunk in section_chunks:

            chunk.page_content = (
                f"Section: {section_name}\n"
                f"{chunk.page_content}"
            )

            chunk.metadata["section"] = section_name

            chunks.append(chunk)

    return chunks
