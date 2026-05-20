from src.ingestion.chunking import HierarchicalChunker


SAMPLE = """Name: Test

EXPERIENCE
Did stuff at Company A.

SKILLS
Python, Spark.

PROJECTS
Project Alpha.
"""


def test_chunker_splits_by_section_headers():
    chunker = HierarchicalChunker()
    chunks = chunker.chunk(SAMPLE, source_id="resume-1")
    sections = [c.section for c in chunks]
    assert "EXPERIENCE" in sections
    assert "SKILLS" in sections
    assert "PROJECTS" in sections
    assert all(c.source_id == "resume-1" for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_chunker_handles_unstructured_documents():
    chunker = HierarchicalChunker()
    chunks = chunker.chunk("Just some free-form text without headers.", source_id="freeform-1")
    assert len(chunks) == 1
    assert chunks[0].section == "BODY"


def test_chunker_returns_empty_for_empty_input():
    chunker = HierarchicalChunker()
    assert chunker.chunk("   ", source_id="empty") == []


def test_chunker_windows_long_sections():
    chunker = HierarchicalChunker(max_chunk_chars=50, overlap=10)
    long_text = "EXPERIENCE\n" + ("x" * 200)
    chunks = chunker.chunk(long_text, source_id="long")
    assert len(chunks) > 1
    assert all(len(c.text) <= 50 for c in chunks)
