"""Build submissions/refs.bib from Crossref/DataCite CSL-JSON (submissions/refs_crossref.json).

Every entry except the two marked MANUAL comes from the DOI's registered metadata (full author lists).
Regenerate the JSON with the DOI list in this file if references change.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
CSL = json.loads((HERE / "refs_crossref.json").read_text(encoding="utf-8"))
MANUAL = {
    # MANUAL: Crossref has no author records for this book (DOI verified: 10.1007/b137616)
    "pulinets2004": dict(type="book", author=[("Pulinets", "Sergey"), ("Boyarchuk", "Kirill")],
                         title="Ionospheric Precursors of Earthquakes", publisher="Springer", address="Berlin",
                         year="2004", doi="10.1007/b137616"),
    # MANUAL: doctoral thesis without a DOI
    "schaer1999": dict(type="phdthesis", author=[("Schaer", "Stefan")],
                       title="Mapping and predicting the Earth's ionosphere using the Global Positioning System",
                       school="University of Bern", year="1999"),
}
FIX = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2013": "--", "\u2014": "---", "\u2019": "'", "\u2018": "'",
                     "\u201c": "``", "\u201d": "''", "\u00a0": " ", "\u2009": " ", "\u202f": " ",
                     "\u2265": "$\\geq$", "\u2264": "$\\leq$"})


# Corrections to registered metadata (each checked against the publisher's page)
NAME_FIXES = {"Corn\ufffd": "Corn\u00e9"}  # Blewitt et al. 2018 (Eos): Crossref stores Corne Kreemer's name corrupted
# AGU article numbers (Crossref returns the manuscript ID or n/a in the page field)
PAGES = {"king2005": "A02104", "boehm2006": "B02406", "le2011": "A02303", "xie2021": "e2020JA028761"}
# Dataset authors as the data centres ask to be credited
DATA_AUTHOR = {"data_era5": "{Copernicus Climate Change Service (C3S)}"}


def tex(s):
    s = str(s)
    for bad, good in NAME_FIXES.items():
        s = s.replace(bad, good)
    s = re.sub(r"<i>(\w+)</i>", r" \1 ", s)  # e.g. 736<i>M</i>6.0+ -> 736 M 6.0+
    s = re.sub(r"<[^>]+>", "", s).translate(FIX)
    s = re.sub(r" {2,}", " ", s)
    return s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def protect(title):
    """Brace words BibTeX styles must not lower-case (acronyms, mixed case, digits, proper names)."""
    words = re.split(r"(\s+)", title)
    out = []
    for w in words:
        core = re.sub(r"[^\w\-]", "", w)
        parts = core.split("-")
        if core and (re.fullmatch(r"[B-HJ-Z]", core) or re.fullmatch(r"M[wslb]?", core) or
                     any(sum(c.isupper() for c in q) >= 2 for q in parts) or any(c.isdigit() for c in core) or
                     core in {"Earth", "Turkey", "Turkey's", "Ridgecrest", "California", "Swarm", "Wind", "ACE",
                              "European", "Centre", "Medium-Range", "Weather", "Forecasts", "Global", "Positioning",
                              "System", "February", "Interdisciplinary"}):
            out.append("{" + w + "}")
        else:
            out.append(w)
    return "".join(out)


def names(auth):
    out = []
    for a in auth:
        if "family" in a:
            out.append(f"{tex(a['family'])}, {tex(a.get('given', ''))}".rstrip(", "))
        elif "literal" in a and re.fullmatch(r"[^,]+, [^,]+", a["literal"]):  # DataCite "Family, Given"
            fam, giv = a["literal"].split(", ")
            out.append(f"{tex(fam)}, {tex(giv)}")
        elif "literal" in a:
            out.append("{" + tex(a["literal"]) + "}")
    return " and ".join(out)


def entry(key, j):
    typ = "dataset" if key.startswith("data_") else j.get("type", "")
    year = j.get("issued", {}).get("date-parts", [[None]])[0][0]
    title = protect(tex(j["title"] if isinstance(j["title"], str) else j["title"][0]))
    f = {"author": names(j.get("author", [])), "title": title, "year": year, "doi": j.get("_doi") or j.get("DOI")}
    if typ in ("journal-article", "article-journal"):
        bt = "article"
        pg = PAGES.get(key) or (j.get("page") or j.get("article-number") or "")
        pg = "" if pg.lower().startswith("n/a") else pg.replace("-", "--")
        jn = tex(j.get("container-title", ""))
        if jn == jn.lower():  # e.g. Crossref registers "pure and applied geophysics" in lower case
            jn = " ".join(w if w in {"and", "of", "the", "for", "in"} else w.capitalize() for w in jn.split())
        f.update(journal=jn, volume=j.get("volume"), number=j.get("issue"), pages=pg)
    elif typ == "dataset":
        bt = "misc"
        f["title"] = "{" + tex(j["title"] if isinstance(j["title"], str) else j["title"][0]) + "}"
        f.update(publisher=tex(j.get("publisher", "")), howpublished="[Dataset]")
        if key in DATA_AUTHOR:
            f["author"] = DATA_AUTHOR[key]
    elif typ == "article" and "arxiv" in f["doi"].lower():
        bt = "misc"
        f.update(howpublished="arXiv preprint arXiv:2401.01773", eprint="2401.01773", archiveprefix="arXiv")
    else:  # USGS ComCat is registered as a generic 'article' at DataCite: it is a dataset
        bt = "misc"
        f["title"] = "{" + tex(j["title"] if isinstance(j["title"], str) else j["title"][0]) + "}"
        f.update(publisher=tex(j.get("publisher", "")), howpublished="[Dataset]")
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items() if v not in (None, ""))
    return f"@{bt}{{{key},\n{body}\n}}\n"


def manual(key, m):
    f = {"author": " and ".join(f"{a}, {b}" for a, b in m["author"]), "title": protect(m["title"]), "year": m["year"]}
    for k in ("publisher", "address", "school", "doi"):
        if k in m:
            f[k] = m[k]
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items())
    return f"@{m['type']}{{{key},\n{body}\n}}\n"


def main():
    parts = ["% Generated by submissions/make_bib.py from DOI metadata. DO NOT EDIT BY HAND.\n"]
    for k, j in CSL.items():
        if k not in MANUAL:
            parts.append(entry(k, j))
    parts += [manual(k, m) for k, m in MANUAL.items()]
    (HERE / "refs.bib").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {len(parts) - 1} entries")


if __name__ == "__main__":
    main()
