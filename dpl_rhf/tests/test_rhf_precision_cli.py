"""CLI contract for the restored orbital-factor precision run."""
from types import SimpleNamespace

import pytest

from dpl_rhf.cli import rhf_train


def test_defaults_select_energy_and_sigma_stopping():
    args = rhf_train.build_parser().parse_args([])
    assert (args.energy_weight, args.stationarity_weight, args.inverse_weight) == (2., 0., 10.)
    assert args.branch_floor == .5
    assert args.no_sea_projection is True
    assert args.epochs == 10000
    assert (args.converge_sigma_kev, args.convergence_window, args.convergence_patience) == (10., 10, 20)
    assert (args.sigma_lr_patience, args.min_lr, args.reset_lr) == (100, 2e-5, False)


@pytest.mark.parametrize("option,value", [
    ("--converge-sigma-kev", "0"), ("--converge-sigma-kev", "nan"),
    ("--converge-sigma-kev", "inf"), ("--convergence-window", "0"),
    ("--convergence-patience", "-1"), ("--sigma-lr-patience", "0"),
    ("--min-lr", "-1"), ("--min-lr", "nan"), ("--lr", "inf"),
    ("--epochs", "-1"), ("--energy-weight", "nan"),
])
def test_invalid_precision_options_rejected(option, value):
    with pytest.raises(SystemExit):
        rhf_train.build_parser().parse_args([option, value])


@pytest.mark.parametrize("argv", [
    ["--reset-lr"], ["--lr", "1e-6", "--min-lr", "2e-5"],
])
def test_inconsistent_schedule_rejected_before_backend(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["rhf_train", *argv])
    with pytest.raises(SystemExit):
        rhf_train.main()


def test_precision_options_reach_trainer(monkeypatch, capsys):
    captured = {}
    monkeypatch.setattr("sys.argv", [
        "rhf_train", "--device", "cpu", "--resume", "--reset-lr",
        "--converge-sigma-kev", ".8", "--convergence-window", "12",
        "--convergence-patience", "25", "--sigma-lr-patience", "80",
        "--min-lr", "1e-5", "--lr", "4e-4", "--out", "unused",
    ])
    monkeypatch.setattr(rhf_train.torch, "set_num_threads", lambda value: None)
    monkeypatch.setattr(rhf_train.torch, "set_num_interop_threads", lambda value: None)
    monkeypatch.setattr(rhf_train.torch, "set_default_dtype", lambda value: None)
    monkeypatch.setattr(rhf_train, "DensityMatrixRHFBackend", lambda case, device, **kw: object())
    monkeypatch.setattr(rhf_train, "RHFTrainingConfig", lambda **kw: SimpleNamespace(**kw))

    def train(backend, config, out):
        captured.update(vars(config))
        assert out == "unused"
        return None, SimpleNamespace(energy_total_no_com=-116., energy_per_a_no_com=-7.25)

    monkeypatch.setattr(rhf_train, "train_rhf", train)
    rhf_train.main()
    assert captured["convergence_sigma_kev"] == .8
    assert captured["convergence_window"] == 12
    assert captured["convergence_patience"] == 25
    assert captured["sigma_lr_patience"] == 80
    assert captured["min_lr"] == 1e-5
    assert captured["reset_lr"] is True
    assert captured["resume"] is True
    assert captured["learning_rate"] == 4e-4
    assert capsys.readouterr().out.startswith("final PKO2")
