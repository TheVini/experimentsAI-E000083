"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Arms: dense (reference, 16-bit weights), tern158 and tern300 (absmean ternary; tern300 is 1.376x wider so that it has about 3 bits per original weight), prune8_* and prune16_* (iterative magnitude
pruning, kept weights stored with 8 or 16 bits, kept fraction chosen so that bits*f + H(f) = budget, H(f) the entropy of the kept positions, the index form most favourable to pruning).
Budgets: 1.585 (= log2 3) and 3.0 bits per original prunable weight; the first conv, the classifier, batch norms and biases are the same full-precision parts in every arm of a width and are not counted.
Confirmatory (Holm over 2): tern minus prune8 at each budget; H0 diff <= 0.5 pp against H1 diff > 0.5 pp, one-sided Welch-Satterthwaite on 10 final seeds each. H1 = both shown.
Exploratory (uncorrected): tern minus prune16 (same test, no correction), dense reference, the realized bits per original weight in both index forms (entropy-coded and 1-bit bitmask), divergences."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS = SP["arms"]
SHIFT = 0.5


def cell(arm, field="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def welch(a, b, shift=0.0):
    d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); t95 = stats.t.ppf(0.975, df)
    return {"diff": float(d), "ci95": [float(d - t95 * se), float(d + t95 * se)], "df": float(df), "p_greater": float(stats.t.sf((d - shift) / se, df))}


def main():
    out = {"cells": {}, "tests": {}}
    L = ["| Arm | Test acc. (%) mean +- std | 95% CI | Kept fraction | Bits / original weight (entropy-coded index) | Bits / original weight (1-bit bitmask) | Train s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        t = cell(a); cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}.yaml", encoding="utf-8"))
        kept = cell(a, "kept").mean() / cell(a, "prunable").mean(); be = cell(a, "bits_per_original_weight_entropy").mean(); bm = cell(a, "bits_per_original_weight_bitmask").mean()
        se = t.std(ddof=1) / math.sqrt(len(t)); t95 = stats.t.ppf(0.975, len(t) - 1)
        out["cells"][a] = {"mean": float(t.mean()), "std": float(t.std(ddof=1)), "kept": float(kept), "bits_entropy": float(be), "bits_bitmask": float(bm), "diverged": int(cell(a, "diverged").sum())}
        L.append(f"| {a} | {t.mean():.2f} +- {t.std(ddof=1):.2f} | [{t.mean() - t95 * se:.2f}, {t.mean() + t95 * se:.2f}] | {kept:.3f} | {be:.2f} | {bm:.2f} | {cell(a, 'train_seconds').mean():.0f} | {int(cell(a, 'diverged').sum())} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    pairs = [("158", "tern158", "prune8_158"), ("300", "tern300", "prune8_300")]
    res = {b: welch(cell(t), cell(p), SHIFT) for b, t, p in pairs}
    adj = dict(zip([b for b, _, _ in pairs], holm(np.array([res[b]["p_greater"] for b, _, _ in pairs]))))
    L += ["", "Confirmatory (Holm over 2): ternary minus 8-bit magnitude-pruned at equal bits, margin 0.5 pp", "", "| Budget | Ternary - prune8 (pp) | 95% CI | df | p (one-sided vs 0.5 pp) | p (Holm) | Ternary better by > 0.5 pp? |", "|---|---|---|---|---|---|---|"]
    ok = 0
    for b, t, p in pairs:
        r = res[b]; shown = bool(adj[b] < 0.05); ok += shown
        out["tests"][b] = {**r, "p_holm": float(adj[b]), "shown": shown}
        L.append(f"| {b} | {r['diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['df']:.1f} | {r['p_greater']:.4g} | {adj[b]:.4g} | {'yes' if shown else 'no'} |")
    h1 = ok == 2; out["h1"] = bool(h1)
    L += ["", "H1 (ternary beats 8-bit pruning by more than 0.5 pp at both budgets): " + ("**supported**" if h1 else "**not supported**"), "",
          "Exploratory (uncorrected): other contrasts (pp, 95% CI)", "", "| Contrast | Difference | 95% CI | p (two-sided) |", "|---|---|---|---|"]
    for lab, x, y in [("tern158 - prune16_158", "tern158", "prune16_158"), ("prune8_158 - prune16_158", "prune8_158", "prune16_158"), ("tern300 - prune16_300", "tern300", "prune16_300"),
                      ("prune8_300 - prune16_300", "prune8_300", "prune16_300"), ("tern300 - tern158", "tern300", "tern158"), ("dense - tern300", "dense", "tern300"), ("dense - prune8_300", "dense", "prune8_300")]:
        r = welch(cell(x), cell(y)); p2 = 2 * min(stats.t.sf(r["diff"] / ((r["ci95"][1] - r["diff"]) / stats.t.ppf(0.975, r["df"])), r["df"]), 1)
        out["tests"][lab] = r
        L.append(f"| {lab} | {r['diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {min(1.0, p2):.4g} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
