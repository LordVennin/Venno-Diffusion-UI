"""Saved pictures are named by date and time as Forge's [datetime] does, and never overwrite a file."""

import datetime
import os
import re
import threading

from venno.pipeline import filenames

NOW = datetime.datetime(2026, 12, 5, 14, 30, 12)


def test_names_and_no_overwrite(tmp_path):
    folder = str(tmp_path / "out" / "2026-12-05")
    first = filenames.write_new(folder, 1234567, b"a", now=NOW)
    assert os.path.basename(first) == "20261205143012-1234567.png"
    # the same second and seed (grid cells, a batch, two programs): numbered on, the first file kept as it was
    names = [os.path.basename(filenames.write_new(folder, 1234567, bytes([k]), now=NOW)) for k in range(3)]
    assert names == ["20261205143012-1234567-1.png", "20261205143012-1234567-2.png", "20261205143012-1234567-3.png"]
    assert open(first, "rb").read() == b"a"
    assert os.path.basename(filenames.write_new(folder, "2x AnimeSharp/V3", b"u", now=NOW)) == "20261205143012-2x_AnimeSharp_V3.png"
    assert os.path.basename(filenames.write_new(folder, "", b"x", now=NOW)) == "20261205143012.png"
    # deleting files frees nothing that could be overwritten (the old counter reused numbers)
    os.remove(first)
    again = filenames.write_new(folder, 1234567, b"b", now=NOW)
    assert os.path.basename(again) == "20261205143012-1234567.png" and len(os.listdir(folder)) == 6


def test_many_writers_at_once(tmp_path):
    folder = str(tmp_path)
    paths = []
    threads = [threading.Thread(target=lambda k=k: paths.append(filenames.write_new(folder, 7, bytes([k]), now=NOW))) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(paths)) == 16 and len(os.listdir(folder)) == 16
    assert sorted(open(p, "rb").read()[0] for p in paths) == list(range(16))
    assert all(re.fullmatch(r"20261205143012-7(-\d+)?\.png", os.path.basename(p)) for p in paths)


def test_both_uis_save_through_it(tmp_path, monkeypatch):
    from PIL import Image

    from venno import config
    from venno.pipeline import metadata

    monkeypatch.setattr(config.args, "outputs_dir", str(tmp_path / "venno"))
    a = metadata.save(Image.new("RGB", (8, 8)), "x\nSteps: 1, Seed: 5", "txt2img", 5)
    b = metadata.save(Image.new("RGB", (8, 8)), "x\nSteps: 1, Seed: 5", "txt2img", 5)
    assert a != b and re.fullmatch(r"\d{14}-5(-1)?\.png", os.path.basename(b)) and os.path.basename(os.path.dirname(a)) == datetime.date.today().isoformat()
    assert Image.open(a).info["parameters"].startswith("x")

    from venno_moss import config as moss_config, metadata as moss_metadata

    monkeypatch.setattr(moss_config.args, "outputs_dir", str(tmp_path / "moss"))
    p = moss_metadata.save(b"png", 9, "grids")
    q = moss_metadata.save(b"png", 9, "grids")
    assert p != q and os.path.basename(os.path.dirname(p)) == "grids" and re.fullmatch(r"\d{14}-9(-1)?\.png", os.path.basename(p))
