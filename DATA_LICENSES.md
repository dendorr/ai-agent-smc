# Third-party data licenses

## ANAC open data (Autorità Nazionale Anticorruzione)

Source: https://dati.anticorruzione.it/opendata (direct file downloads only).

Datasets used by `scripts/datasets/fetch_anac.py`:

- `cig-YYYY` (monthly CIG files)
- `aggiudicazioni`
- `stazioni-appaltanti`

Attribution: contains data from ANAC, © Autorità Nazionale Anticorruzione.

License: assumed to be **Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)**
(not yet confirmed against the portal's license page). Note: some third-party catalogues (for
example the Open Contracting Partnership data registry) list the same data
under CC BY 4.0. Until ANAC clarifies, the more restrictive CC BY-SA 4.0 is
assumed, so any redistributed derivative would have to carry the same license.

## What this repository does and does not contain

- Raw ANAC files are downloaded at runtime into `data/tenders/` and are never
  committed (`data/` is gitignored).
- The derived SQLite database (`memory/tenders.sqlite`) is also never
  committed or redistributed (`memory/` and `*.sqlite` are gitignored).
- Only the code that downloads and transforms the data is published.

## Personal data

The ANAC datasets that identify economic operators and individuals
(`aggiudicatari`, `partecipanti`) are intentionally **not** downloaded or
ingested. The pipeline works only on tender-level and contracting-authority
data.
