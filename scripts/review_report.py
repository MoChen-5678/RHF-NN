#!/usr/bin/env python3
"""Collect the referee-response computations into one Markdown report."""

import argparse
import csv
import json
import re
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def stationarity_table(root: Path) -> list[str]:
    lines = ["| 核 | d_Σ (keV) | (I−P)hQ (MeV) | (Π−P)h^∇Q (MeV) | 1e-4 步能量下降 (keV/A) | 与参考 ΔE/A (keV) | 松弛后 ΔE/A (keV) | 松弛后 Δr_ch (fm) | 松弛后能级最大移动 (keV) | 松弛后 (Π−P)h^∇Q (MeV) | 松弛前/后能级 MAE (keV) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path in sorted(root.glob("*/stationarity.json")):
        d = _load(path)
        f, r, c = d["final_state"], d["relaxed_state"], d["changes_by_relaxation"]
        mae = lambda v: "—" if v is None else f"{1000 * v:.1f}"
        lines.append(
            f"| {path.parent.name} | {f['d_sigma_kev']:.2f} | {f['field_residual_rms_mev']:.4f} | "
            f"{f['energy_residual_rms_mev']:.4f} | {f['probe_step_1e-4_energy_gain_kev_per_a']:.3f} | "
            f"{d['reference_energy_per_a_difference_kev']:+.3f} | {c['energy_per_a_kev']:+.3f} | "
            f"{c['charge_radius_fm']:+.1e} | {1000 * c['occupied_level_shift_max_abs_mev']:.2f} | "
            f"{r['energy_residual_rms_mev']:.4f} | {mae(f['occupied_level_mae_vs_core_mev'])} / {mae(r['occupied_level_mae_vs_core_mev'])} |")
    return lines


def control_table(root: Path) -> list[str]:
    lines = ["| 运行 | 收敛 | 泛函评估次数 (epoch) | 训练墙时 (s) | E/A (MeV) | (I−P)hQ (MeV) | (Π−P)h^∇Q (MeV) | d_Σ (keV) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for summary_path in sorted(root.glob("*/summary.json")):
        name = summary_path.parent.name
        s = _load(summary_path)
        conv = s.get("convergence") or {}
        timing = s.get("timing") or {}
        st = _load(root / f"{name}_stationarity" / "stationarity.json")
        fs = st["final_state"] if st else {}
        lines.append(
            f"| {name} | {conv.get('converged')} | {conv.get('epochs_completed')} | "
            f"{timing.get('training_wall_seconds', float('nan')):.0f} | {s['energy_per_a_no_com_mev']:.5f} | "
            f"{fs.get('field_residual_rms_mev', float('nan')):.4f} | {fs.get('energy_residual_rms_mev', float('nan')):.4f} | "
            f"{fs.get('d_sigma_kev') or float('nan'):.2f} |")
    status = (root / "status").read_text() if (root / "status").exists() else ""
    walls = dict(re.findall(r"^(\S+) train exit=\S+ wall=(\d+)s", status, re.M))
    # Runs without an exported state (collapsed or stopped): last logged epoch.
    for log in sorted(root.glob("*.log")):
        name = log.stem
        if name.endswith("_stationarity") or (root / name / "summary.json").exists():
            continue
        epochs = [l for l in log.read_text().splitlines() if l.startswith("epoch=")]
        if not epochs:
            continue
        last = dict(re.findall(r"(\w[\w/]*)=\s*(\S+)", epochs[-1]))
        crashed = "RuntimeError" in log.read_text()
        lines.append(
            f"| {name} | False ({'塌缩/崩溃' if crashed else '手动停止，未收敛'}) | {last['epoch']} | {walls.get(name, '—')} | "
            f"{float(last['E/A']):.5f} | — | {float(last['stationarity']):.4f} (训练诊断) | {float(last['dSigma']):.0f} |")
    return lines


def grid_table(path: Path) -> list[str]:
    d = _load(path)
    if d is None:
        return ["(grid study missing)"]
    lines = ["| h (fm) | 点数 | 同一态 max\\|Δ_b\\| (MeV) | 同一态 ‖(I−P)Δ_bQ‖/轨道 (MeV) | 同一态 E/A (MeV) | 同一态 n1p 劈裂 (MeV) | 重优化后 E/A (MeV) | 重优化后 n1p 劈裂 (MeV) | 重优化后 ‖(I−P)Δ_bQ‖/轨道 (MeV) |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in d["rows"]:
        same, delta, rel = row["same_state"], row["same_state_delta"], row.get("relaxed")
        lines.append(
            f"| {row['mesh_spacing_fm']} | {row['points']} | {delta['delta_max_abs_mev']:.2f} | "
            f"{delta['delta_residual_per_orbital_mev']:.4f} | {same['energy_per_a_mev']:.5f} | "
            f"{row['same_state_n1p_splitting_mev']:.4f} | "
            + (f"{rel['energy_per_a_mev']:.5f} | {rel['n1p_splitting_mev']:.4f} | {rel['delta_residual_per_orbital_mev']:.4f} |"
               if rel else "— | — | — |"))
    return lines


def reference_table(root: Path, archived: dict[str, Path]) -> list[str]:
    lines = ["| 参考解 | 迭代 | 末残差 | E/A 参考 (MeV) | NN−参考 ΔE/A (keV) | 能级 MAE (keV) | 非局域 R 聚合相对误差 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, base in archived.items():
        for label, path in (("500 (归档)", base / "core" / "detailed_comparison.json"),
                            ("延长", next(iter(root.glob(f"{name}_maxit*/detailed_comparison.json")), Path("/none")))):
            d = _load(path)
            if d is None:
                lines.append(f"| {name} {label} | — | — | — | — | — | — |")
                continue
            diff = d["differences"]
            nl = diff.get("nonlocal_density_R", {})
            agg = nl.get("aggregate_relative_l2_percent") if isinstance(nl, dict) else None
            lines.append(
                f"| {name} {label} | {d['core_iterations']} | {d['core_final_residual']:.2e} | "
                f"{d['core']['e_per_A_no_com']:.6f} | {1000 * diff['energy_per_a_no_com_mev']:+.3f} | "
                f"{1000 * diff['occupied_level_mae_mev']:.1f} | {(f'{agg:.3f}%' if agg is not None else '—')} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--archive-heavy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    levels = _load(args.results / "levels" / "level_selection_check.json")
    lines = ["# 审稿意见对应计算结果", "",
             "## 1. 末态驻定性与直接轨道松弛", "", *stationarity_table(args.results / "stationarity"), "",
             "## 2. 网络与直接径向因子 Q 的同条件对照", "", *control_table(args.results / "control"), "",
             "## 3. 离散修正 Δ_b 的网格尺度（PKA1 ¹⁶O，盒半径 20 fm）", "",
             *grid_table(args.results / "grid_PKA1_O16" / "grid_study.json"), "",
             "## 4a. 重核参考解延长迭代", "",
             *reference_table(args.results / "reference_extended",
                              {n: args.archive_heavy / n for n in ("PKA1_Sn132", "PKO2_Pb208")}), "",
             "## 4b. 旋转不变选态与 Ca48 自旋–轨道劈裂", "", "```json",
             json.dumps({"totals": levels["totals"], "Ca48": levels["Ca48_neutron_1d3/2-1d5/2_splitting"]}, indent=2)
             if levels else "(missing)", "```"]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
