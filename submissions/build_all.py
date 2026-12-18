"""Rebuild refs.bib and all three journal versions; copy the PDFs to submissions/pdf/.

    python submissions/build_all.py

Needs pdflatex, bibtex and biber on PATH (MiKTeX or TeX Live).
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SUB = Path(__file__).resolve().parent
ROOT = SUB.parent
PDF = SUB / "pdf"


def run(cmd, cwd, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, errors="ignore")
    return r.returncode


def latex(cwd, name, outdir="build"):
    return run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={outdir}", f"{name}.tex"], cwd)


def check(log):
    t = Path(log).read_text(errors="ignore")
    bad = re.findall(r"^!.*|.*undefined.*", t, re.M)
    pages = re.search(r"\((\d+) pages?", t.replace("\n", ""))
    return bad, int(pages.group(1)) if pages else 0


def main():
    subprocess.run([sys.executable, str(SUB / "make_bib.py")], check=True)
    subprocess.run([sys.executable, str(SUB / "seismica" / "build_seismica.py")], check=True)
    PDF.mkdir(exist_ok=True)
    env = dict(os.environ, BIBINPUTS=f"{SUB}{os.pathsep}")
    jobs = [  # (label, directory, tex name, bibliography tool, output pdf name)
        ("TGRS", ROOT, "main", "bibtex", "TGRS_Jichkar_LAIC_census.pdf"),
        ("GRL", SUB / "grl", "grl", "bibtex", "GRL_Jichkar_LAIC_census.pdf"),
        ("GRL-SI", SUB / "grl", "grl_si", None, "GRL_Jichkar_LAIC_census_SupportingInformation.pdf"),
        ("Seismica", SUB / "seismica", "seismica", "biber", "Seismica_Jichkar_LAIC_census.pdf"),
    ]
    ok = True
    for label, d, name, bib, out in jobs:
        (d / "build").mkdir(exist_ok=True)
        run(["pdflatex", "-interaction=nonstopmode", "-output-directory=build", f"{name}.tex"], d)  # first pass: no halt
        if bib == "bibtex":
            run(["bibtex", f"build/{name}"], d, env)
        elif bib == "biber":
            run(["biber", "--input-directory", "build", "--output-directory", "build", name], d)
        latex(d, name)
        rc = latex(d, name)
        bad, pages = check(d / "build" / f"{name}.log")
        status = "OK" if rc == 0 and not bad else "PROBLEMS"
        ok &= status == "OK"
        print(f"{label:9s} {status:8s} {pages:2d} pages  -> pdf/{out}")
        for b in bad[:5]:
            print("          ", b.strip()[:120])
        shutil.copy(d / "build" / f"{name}.pdf", PDF / out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
