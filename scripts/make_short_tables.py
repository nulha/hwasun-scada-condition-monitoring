"""Derive the row files of the condensed manuscript from the full row files.

    python3 scripts/make_short_tables.py paper/tables

sota_det.tex -> sota_det_a.tex (5 % derating, compact row names, main text)
                sota_det_b.tex (mean over the eleven faults)
calib.tex    -> calib_short.tex (proposed combination against the range of the others)
"""
import re, sys
from pathlib import Path

T = Path(sys.argv[1])
GROUPS = {"binned scale": " + B", "own predictive scale": ", own scale", "slope-based scale": " + S", "without a normal power model": ""}
SHORT = {"Gaussian process": "GP", "Gradient boosting": "GBM", "Deep ensemble": "DE", "IEC curve": "IEC curve", "NN": "NN", "LSTM": "LSTM",
         "PINN (proposed)": "PINN", "Autoencoder, residual of reconstructed power": "AE, residual of reconstructed power",
         "Autoencoder, reconstruction error": "AE, reconstruction error", "Isolation forest": "IF"}

def panels(lines):
    """Split a row file into panels: [(header line, [body lines])]."""
    out = []
    for ln in lines:
        if re.match(r"\\multicolumn\{\d+\}\{c\}\{\(\\textbf\{[a-z]\}\)", ln): out.append((ln, []))
        elif out: out[-1][1].append(ln)
    return [(h, [b for b in body]) for h, body in out]

def strip_rules(body):
    while body and body[0] == r"\midrule": body = body[1:]
    while body and body[-1] == r"\midrule": body = body[:-1]
    return body

# benchmark detection table
pa, pb = panels((T / "sota_det.tex").read_text().splitlines())
rows, suffix = [], None
for ln in strip_rules(pa[1]):
    g = re.match(r"\\multicolumn\{7\}\{l\}\{\\textit\{(.*)\}\} \\\\$", ln)
    if g:
        suffix = next(s for k, s in GROUPS.items() if k in g.group(1))
        if rows: rows.append(r"\midrule")
        continue
    name, rest = ln.removeprefix(r"\quad ").split(" & ", 1)
    proposed = name.endswith("(proposed)")
    rows.append(f"{SHORT[name]}{suffix}{' (proposed)' if proposed else ''} & {rest}")
assert sum(r != r"\midrule" for r in rows) == 15, rows
(T / "sota_det_a.tex").write_text("\n".join(rows) + "\n")
(T / "sota_det_b.tex").write_text("\n".join(strip_rules(pb[1])) + "\n")

# calibration table
cal = {re.search(r"\(\\textbf\{([a-d])\}\)", h).group(1): strip_rules(b) for h, b in panels((T / "calib.tex").read_text().splitlines())}
TITLE = {"a": r"(\textbf{a}) False alarm episodes per 1000~h, threshold of the validation quarter",
         "b": r"(\textbf{b}) False alarm episodes per 1000~h, prequential threshold",
         "d": r"(\textbf{c}) Detection rate of a 5\% derating, prequential threshold"}
out = []
for key, title in TITLE.items():
    vals = {ln.split(" & ")[0]: [c.strip() for c in ln.removesuffix(r"\\").split(" & ")[1:]] for ln in cal[key]}
    prop = vals.pop("PINN + S (proposed)")
    assert len(vals) == 6 and all(len(v) == 6 for v in vals.values())
    rng = [f"{min(col, key=float)}--{max(col, key=float)}" for col in zip(*vals.values())]
    if out: out.append(r"\midrule")
    out += [rf"\multicolumn{{7}}{{c}}{{{title}}} \\", r"\midrule", "PINN + S (proposed) & " + " & ".join(prop) + r" \\",
            "Other six methods (range) & " + " & ".join(rng) + r" \\"]
(T / "calib_short.tex").write_text("\n".join(out) + "\n")
for f in ("sota_det_a", "sota_det_b", "calib_short"): print(f"--- {f}.tex"); print((T / f"{f}.tex").read_text(), end="")
