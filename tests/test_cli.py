import pytest
from matplotlib.animation import FuncAnimation

from quantsims.__main__ import main
from quantsims.registry import SIMULATIONS
from quantsims.render import save


def test_list_prints_every_simulation(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for name in SIMULATIONS:
        assert name in out


def test_unknown_name_exits_2_with_valid_names(capsys, tmp_path):
    assert main(["render", "nope", "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "nope" in err and "monte-carlo" in err


@pytest.mark.parametrize("name", list(SIMULATIONS))
def test_render_fast_writes_mp4(name, tmp_path):
    assert main(["render", name, "--out", str(tmp_path), "--fast"]) == 0
    out = tmp_path / f"{name}.mp4"
    assert out.exists() and out.stat().st_size > 0


def test_render_all_fast(tmp_path):
    assert main(["render", "all", "--out", str(tmp_path), "--fast"]) == 0
    assert {p.stem for p in tmp_path.glob("*.mp4")} == set(SIMULATIONS)


def test_save_rejects_non_mp4(tmp_path):
    anim = SIMULATIONS["backtest"].build(True)
    assert isinstance(anim, FuncAnimation)
    with pytest.raises(ValueError, match=".mp4"):
        save(anim, tmp_path / "out.gif")
    with pytest.raises(ValueError, match="fps"):
        save(anim, tmp_path / "out.mp4", fps=0)


def test_render_failure_is_reported(tmp_path, capsys, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("quantsims.__main__.save", boom)
    assert main(["render", "backtest", "--out", str(tmp_path), "--fast"]) == 1
    assert "disk full" in capsys.readouterr().err
