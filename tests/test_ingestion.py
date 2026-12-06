import io

import pytest
from docx import Document

from app.ingestion.parser import chunk_text, extract_text, split_sentences

from .samples import ORIGINAL, UNRELATED


def test_split_sentences():
    assert len(split_sentences(ORIGINAL + " " + UNRELATED)) == 3


def test_chunk_text_overlaps_windows():
    text = " ".join(f"Sentence number {i} is here." for i in range(10))
    chunks = chunk_text(text, sentences_per_chunk=4, overlap=2)
    assert chunks[0].start_sentence == 0 and chunks[0].end_sentence == 3
    assert chunks[1].start_sentence == 2  # overlap of 2 sentences
    assert chunks[-1].end_sentence == 9  # last sentence is always covered


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("A. B. C.", sentences_per_chunk=2, overlap=2)


def test_extract_text_plain_and_docx():
    assert extract_text(b"hello   world\r\n\r\n\r\n\r\nbye", "a.txt") == "hello world\n\nbye"

    buffer = io.BytesIO()
    document = Document()
    document.add_paragraph("First paragraph.")
    document.add_paragraph("Second paragraph.")
    document.save(buffer)
    assert extract_text(buffer.getvalue(), "essay.DOCX") == "First paragraph.\nSecond paragraph."


@pytest.mark.parametrize(
    ("content", "filename", "message"),
    [
        (b"data", "notes.exe", "Unsupported file type"),
        (b"%PDF-not-really", "broken.pdf", "corrupt"),
        (b"PK-not-a-docx", "broken.docx", "corrupt"),
        (b"   \n  ", "empty.txt", "No text"),
    ],
)
def test_extract_text_rejects_unusable_files(content, filename, message):
    with pytest.raises(ValueError, match=message):
        extract_text(content, filename)
