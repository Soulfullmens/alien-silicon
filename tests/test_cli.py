from aliensilicon.cli import main
from aliensilicon.tasks import BASELINES


def test_judge_exit_codes(tmp_path, capsys):
    assert main(["judge", str(BASELINES / "softmax_naive.py"), "--task", "w2"]) == 0
    assert "CORRECT" in capsys.readouterr().out
    bad = tmp_path / "bad.py"
    bad.write_text((BASELINES / "softmax_naive.py").read_text().replace("    x = sub(x, m)\n", ""))
    assert main(["judge", str(bad), "--task", "w2"]) == 1
    assert "S3" in capsys.readouterr().out


def test_tasks_lists_all(capsys):
    assert main(["tasks"]) == 0
    out = capsys.readouterr().out
    assert all(t in out for t in ("w1", "w2", "w3"))


def test_run_profile_and_chips(capsys):
    assert main(["run", str(BASELINES / "gemm_naive.py"), "--task", "w1"]) == 0
    out = capsys.readouterr().out
    assert "cycles:" in out and "t4-guess" in out and "frac_lb" in out
    assert main(["profile", str(BASELINES / "attention_naive.py"), "--task", "w3",
                 "--chip", "blackwell-like-guess"]) == 0
    assert "occupancy" in capsys.readouterr().out
    assert main(["chips", "list"]) == 0
    assert "balanced-guess" in capsys.readouterr().out
    assert main(["chips", "validate", "t4-guess"]) == 0
    assert main(["chips", "show", "nope"]) == 1


def test_chips_generate(tmp_path, capsys):
    assert main(["chips", "generate", "--n", "3", "--seed", "2", "--out", str(tmp_path)]) == 0
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 3
    assert main(["chips", "validate", str(files[0])]) == 0
