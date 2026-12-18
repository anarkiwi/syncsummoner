"""The archive file names the campaign runner and the probe commands share."""

# pylint: disable=missing-function-docstring

import pytest

from syncsummoner import naming


def test_a_slug_names_its_own_files_again():
    for program in ("Teletext", "czartroniks/Teletext", "//", "a b/c"):
        stem = naming.slug(program)
        assert naming.slug(stem) == stem
        plan = naming.plan_path("takes", stem)
        assert naming.plan_slug(plan) == stem
        assert naming.take_chunk(naming.take_path("takes", stem, 7)) == 7


def test_a_take_not_named_for_a_chunk_is_refused():
    with pytest.raises(ValueError, match="not named"):
        naming.take_chunk("take.mkv")


def test_the_last_attempt_skips_records_that_are_not_attempts():
    meta = {naming.attempt_key(1): {}, naming.attempt_key(12): {"fault": "x"}, "judged": {}}
    assert naming.last_attempt(meta) == 12
    assert naming.last_attempt({"judged": {}}) == 0


def test_filed_faults_read_back_their_messages(tmp_path):
    path = naming.faults_path(tmp_path)
    assert naming.logged_faults(path) == []
    path.parent.mkdir()
    lines = (
        naming.fault_line("t", "P", 0, "lost\tsignal") + "short\tline\n" + naming.fault_line("t", "Q", 1, "x")
    )
    path.write_text(lines, encoding="utf-8")
    assert naming.logged_faults(path) == ["lost\tsignal", "x"]


def test_a_program_list_reads_back_whole():
    programs = [("lzx/Roll Shutter", "com.lzx.roll"), ("Passthru", "builtin")]
    text = naming.program_list(programs)
    assert naming.read_program_list(text + "\n  \n") == programs


def test_a_record_not_yet_written_reads_empty(tmp_path):
    meta = naming.meta_path(tmp_path / "take-P-00.mkv")
    assert naming.read_record(meta) == {}
    meta.write_text('{"attempt-1": {}}', encoding="utf-8")
    assert naming.read_record(meta) == {"attempt-1": {}}
