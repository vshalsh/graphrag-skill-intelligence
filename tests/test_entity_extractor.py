from pathlib import Path

from src.extraction.entity_extractor import EntityExtractor
from src.extraction.schemas import ExtractionResult
from src.ingestion.chunking import Chunk

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "config" / "graph_schema.json"


def test_extractor_returns_validated_result(mock_ollama):
    extractor = EntityExtractor(mock_ollama, schema_path=SCHEMA_PATH)
    chunk = Chunk(source_id="resume-1", section="SKILLS", text="PySpark expert.")

    result = extractor.extract(chunk)

    assert isinstance(result, ExtractionResult)
    assert {n.id for n in result.nodes} == {"vishal-sharma", "pyspark"}
    assert result.edges[0].type == "HAS_SKILL"


def test_extractor_prompt_includes_allowed_labels(mock_ollama):
    extractor = EntityExtractor(mock_ollama, schema_path=SCHEMA_PATH)
    chunk = Chunk(source_id="r", section="SKILLS", text="text")

    extractor.extract(chunk)

    args, kwargs = mock_ollama.generate_json.call_args
    prompt = args[0]
    assert "Professional" in prompt
    assert "HAS_SKILL" in prompt
    assert "text" in prompt


def test_extractor_recovers_from_invalid_json(mock_ollama):
    mock_ollama.generate_json.return_value = {"nodes": "not-a-list"}
    extractor = EntityExtractor(mock_ollama, schema_path=SCHEMA_PATH)

    result = extractor.extract(Chunk(source_id="r", section="x", text="t"))

    assert result.nodes == []
    assert result.edges == []
