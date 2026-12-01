"""Turn results/*.json into LaTeX macros that replace the manuscript placeholders.

Writes \\newcommand definitions, e.g. \\KappaZSWalch, which the manuscript uses once
real results exist. Usage: python scripts/fill_tables.py results/ out.tex
"""
import glob
import json
import os
import sys

import numpy as np


def macro(name):
    return "".join(ch for ch in name.title() if ch.isalnum())


def main(res_dir, out):
    lines = []
    for fp in sorted(glob.glob(os.path.join(res_dir, "*.json"))):
        d = json.load(open(fp))
        key = macro(os.path.basename(fp)[:-5])
        if "kappa" in d:
            lo, hi = d["kappa_ci95"]
            lines.append(f"\\newcommand{{\\Kappa{key}}}{{{d['kappa']:.2f} ({lo:.2f}--{hi:.2f})}}")
            lines.append(f"\\newcommand{{\\KappaShort{key}}}{{{d['kappa']:.2f}}}")
            lines.append(f"\\newcommand{{\\Acc{key}}}{{{100 * d['acc']:.1f}}}")
            lines.append(f"\\newcommand{{\\MFone{key}}}{{{d['macro_f1']:.2f}}}")
            f1c = d.get("f1_per_class", [])
            if len(f1c) == 4:
                lines.append(f"\\newcommand{{\\FOneWake{key}}}{{{f1c[0]:.2f}}}")
                lines.append(f"\\newcommand{{\\FOneLight{key}}}{{{f1c[1]:.2f}}}")
                lines.append(f"\\newcommand{{\\FOneDeep{key}}}{{{f1c[2]:.2f}}}")
                lines.append(f"\\newcommand{{\\FOneRem{key}}}{{{f1c[3]:.2f}}}")
            if "n_nights" in d:
                lines.append(f"\\newcommand{{\\Nights{key}}}{{{d['n_nights']}}}")
            for param, tag in [("TST", "Tst"), ("SE", "Se"), ("WASO", "Waso"), ("Deep%", "Deep"), ("REM%", "Rem")]:
                ba = d.get("bland_altman", {}).get(param)
                if ba:
                    lines.append(
                        f"\\newcommand{{\\BA{tag}{key}}}{{{ba['bias']:+.1f} [{ba['loa_low']:+.1f}, {ba['loa_high']:+.1f}]}}"
                    )
        elif "kappa_reps" in d:
            k = np.array(d["kappa_reps"])
            lines.append(f"\\newcommand{{\\Kappa{key}}}{{{k.mean():.2f} $\\pm$ {k.std():.2f}}}")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} macros to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
