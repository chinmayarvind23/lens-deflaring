import argparse
import csv
from pathlib import Path

MODELS = ["input", "base", "run2", "run4", "geo", "run5", "target"]
METRICS = ["psnr", "ssim", "psnr_sign", "g_psnr", "global_psnr", "musiq", "niqe", "brisque"]
GROUPS = {"all": "all", "heldout": "unseen_by_all_models"}


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, required=True, help="aggregate_evaluation.py --out folder")
    p.add_argument("--flare", type=Path, required=True, help="flare_psnr.py --out folder")
    p.add_argument("--out", type=Path, help="Also write the tables here (default <report>/tables.txt)")
    a = p.parse_args()
    summ, lines = {}, []
    for g, name in GROUPS.items():
        for r in rows(a.report / f"summary_{name}.csv"):
            summ[(g, r["model"], r["metric"])] = (float(r["mean"]), int(r["n"]))
    for r in rows(a.flare / "summary.csv"):
        g = {v: k for k, v in GROUPS.items()}.get(r["group"])
        if g and r["seeds"] == "main":
            summ[(g, r["model"], r["metric"])] = (float(r["mean"]), int(r["n"]))
    for g in GROUPS:
        lines.append(f"== {g}: mean (n)")
        lines.append("model".ljust(7) + "".join(m.rjust(14) for m in METRICS))
        for m in MODELS:
            cells = []
            for met in METRICS:
                x = summ.get((g, m, met))
                cells.append((f"{x[0]:9.3f} ({x[1]})" if x else "-").rjust(14))
            lines.append(m.ljust(7) + "".join(cells))
    lines.append("== held-out paired run2 - base: diff [CI] wins/losses p")
    paired = {r["metric"]: r for r in rows(a.report / "paired_vs_base_unseen_by_all_models.csv") if r["model"] == "run2"}
    paired.update({r["metric"]: r for r in rows(a.flare / "paired_vs_base.csv")
                   if r["model"] == "run2" and r["group"] == "unseen_by_all_models"})
    for met in ["psnr", "ssim", "psnr_sign", "g_psnr", "global_psnr", "niqe", "brisque", "musiq"]:
        r = paired.get(met)
        if r:
            lines.append(f"{met} {r['n']} {float(r['mean_difference']):+.3f} [{float(r['ci_low']):+.3f}, "
                         f"{float(r['ci_high']):+.3f}] {r['wins']}/{r['losses']} p={float(r['sign_test_p']):.3g}")
    text = "\n".join(lines)
    print(text)
    (a.out or a.report / "tables.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
