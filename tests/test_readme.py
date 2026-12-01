import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_quickstart_runs_and_does_what_it_says():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert blocks, "README has no python block"
    ns: dict = {}
    exec(compile(blocks[0], "README.md", "exec"), ns)
    assert report_ok(ns["report"]) and (ns["fixed"] == ns["code"]).all()  # the dead tower was repaired
    assert ns["spec"].capacity() == (1, 1)
    assert not ns["rep"].ok  # detect-only run flags it


def report_ok(rep):
    return rep.ok and rep.n_corrected == rep.n_columns
