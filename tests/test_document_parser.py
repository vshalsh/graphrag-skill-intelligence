from src.ingestion.document_parser import main, parse_documents


def test_parse_documents_reads_supported_files(tmp_path):
    (tmp_path / "a.txt").write_text("SKILLS\nPython.\n")
    (tmp_path / "b.md").write_text("EXPERIENCE\nDid stuff.\n")
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01")

    chunks = parse_documents(tmp_path)
    sources = {c.source_id for c in chunks}
    assert sources == {"a", "b"}


def test_dry_run_does_not_touch_databases(tmp_path, capsys):
    (tmp_path / "resume.txt").write_text("SKILLS\nPython, Spark.\n")
    rc = main(["--data_dir", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Dry run requested" in out
    assert "[resume/SKILLS]" in out


def test_missing_data_dir_raises(tmp_path):
    missing = tmp_path / "does-not-exist"
    try:
        main(["--data_dir", str(missing), "--dry-run"])
    except SystemExit as exc:
        assert "does not exist" in str(exc)
    else:
        raise AssertionError("expected SystemExit for missing data_dir")
