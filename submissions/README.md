# Journal submission versions

Rebuild everything (bibliography + all PDFs): `python submissions/build_all.py` → `submissions/pdf/`.
All numbers come from the pipeline macro files (`census_numbers.tex`, `hourly_numbers.tex`, `paper_numbers.tex`);
references come from DOI metadata (`refs_crossref.json` → `make_bib.py` → `refs.bib`, full author lists).

Submit to **one journal at a time** (all three forbid simultaneous submission).

| | IEEE TGRS | GRL (AGU) | Seismica |
|---|---|---|---|
| Source | `../main.tex` | `grl/grl.tex` + `grl/grl_si.tex` | `seismica/seismica.tex` (generated from `main.tex` by `build_seismica.py`) |
| PDF | `pdf/TGRS_…pdf` (7 pp) | `pdf/GRL_…pdf` (10 pp) + Supporting Information (4 pp) | `pdf/Seismica_…pdf` (19 pp) |
| Length | 7 pages (≤ 10 without overlength charge*) | 7.98 of 12 publication units | ~3,500 words of < 10,000; 8 of ≤ 10 display items |
| Abstract | 243 words (≤ 250) | 138 words (≤ 150) | 176 words (≤ 200) |
| Extras | Index Terms | 3 Key Points (≤ 140 chars), Plain Language Summary (170 words), Open Research | Non-technical summary (166 words), CRediT, Data & code, Competing interests |
| References | IEEE numeric | AGU / apacite author-year with DOIs | APA (biblatex-apa) with full author lists and DOIs |
| Layout | IEEEtran two-column | single column, double spaced, line numbers | 12 pt, double spaced, line numbers, figures in text |

*TGRS overlength threshold from third-party sources; confirm on the official GRSS author page.

## Before submitting (only you can do these)
- [ ] **AI-use disclosure** (all three, in Acknowledgment(s)): review the drafted statement (`TODO(author)`) and make it accurate. IEEE, AGU and Seismica all require disclosure of generative-AI assistance.
- [ ] **ORCID** iD (required by Seismica, requested by AGU and IEEE) — Seismica front page has a `TODO(author)`.
- [ ] **Zenodo DOI for the code**: AGU's Open Research section expects a persistent identifier; archive a GitHub release on Zenodo and replace the `TODO(author)` in GRL and Seismica.
- [ ] **Co-authors / mentor**: if a supervisor contributes, add them and update the CRediT statement.
- [ ] **Preprint**: post to EarthArXiv first if you want public priority; give the preprint DOI in the cover letter / "Comments to the Editor".
- [ ] **Seismica**: put the main-text word count and suggested reviewers in "Comments to the Editor".
- [ ] **GRL**: Supporting Information is uploaded as a separate file. At revision AGU needs editable LaTeX + `.bib`; paste the sections into the official Overleaf GRL template (`agujournal2019`).
- [ ] **TGRS**: author biography (and photo) at final submission; submit via the IEEE Author Portal.
- [ ] Read the final PDF of the chosen version once, end to end.
