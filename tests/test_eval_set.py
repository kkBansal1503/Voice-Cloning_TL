from build_eval_set import read_transcripts


def test_read_transcripts(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "txt.done.data").write_text(
        '( arctic_a0001 "Author of the danger trail, Philip Steels, etc." )\n'
        '( arctic_a0002 "Not at this particular case, Tom, apologized Whittemore." )\n', encoding="utf-8")
    t = read_transcripts(tmp_path)
    assert t["arctic_a0001"].startswith("Author")
    assert len(t) == 2
