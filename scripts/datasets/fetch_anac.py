"""Download and ingest ANAC public procurement open data into SQLite.

Pipeline:
  1. Download monthly CIG zips, the awards zip and the contracting
     authorities zip into TENDERS_DATA_DIR (skip if present, resume partials,
     sha256 manifest).
  2. Stream the CIG files and keep competitive procedures whose CPV matches
     one of TENDERS_CPV_PREFIXES.
  3. Stream the awards file and keep informative awards for those CIGs.
  4. Join with the contracting authorities and write the `tenders` table to
     TENDERS_DB_PATH atomically.

Personal-data datasets (aggiudicatari, partecipanti) are intentionally never
downloaded.

Usage:
  python scripts/datasets/fetch_anac.py [--years 2023,2024] [--cpv 45,4542] [--skip-download]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import statistics
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.config import (  # noqa: E402
    ANAC_DOWNLOAD_BASE_URL,
    TENDERS_CPV_PREFIXES,
    TENDERS_DATA_DIR,
    TENDERS_DB_PATH,
    TENDERS_YEARS,
)

MANIFEST_NAME = "manifest.json"
USER_AGENT = "Mozilla/5.0 (compatible; opendata-fetch)"
# The WAF answers some requests with a ~270 byte HTML page and status 200.
MIN_ZIP_BYTES = 100_000

CIG_COLUMNS = [
    "cig", "oggetto_gara", "oggetto_lotto", "importo_lotto", "importo_sicurezza",
    "tipo_scelta_contraente", "cod_cpv", "descrizione_cpv",
    "cf_amministrazione_appaltante", "denominazione_amministrazione_appaltante",
    "sezione_regionale", "provincia", "data_pubblicazione",
]
AWARD_COLUMNS = [
    "cig", "esito", "criterio_aggiudicazione", "importo_aggiudicazione",
    "ribasso_aggiudicazione", "numero_offerte_ammesse", "data_aggiudicazione_definitiva",
]
AUTHORITY_COLUMNS = ["codice_fiscale", "natura_giuridica_descrizione", "provincia_nome"]

TENDER_COLUMNS = [
    "cig", "oggetto", "cpv", "descrizione_cpv", "tipo_procedura", "criterio",
    "importo_base", "importo_sicurezza", "ribasso", "importo_aggiudicazione",
    "n_offerte", "ente_cf", "ente_nome", "ente_natura", "regione", "provincia",
    "data_pubblicazione", "data_aggiudicazione", "anno",
]
NON_COMPETITIVE_MARKERS = ("DIRETTO", "ADESIONE")
REGION_PREFIX = "SEZIONE REGIONALE "
UNKNOWN_REGION = "NON CLASSIFICATO"

csv.field_size_limit(10_000_000)


# Parsing helpers

def parse_decimal(value: str | None) -> float | None:
    """Parse a number written with '.' or ',' decimals; None if empty or invalid."""
    text = (value or "").strip().replace(" ", "")
    if not text:
        return None
    if "," in text and "." in text:
        # The separator that appears last is the decimal one.
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def parse_int(value: str | None) -> int | None:
    number = parse_decimal(value)
    return int(number) if number is not None else None


def is_framework_call_off(text: str) -> bool:
    """True if the object describes adhesion to / a call-off under an existing framework agreement.

    Such lots inherit the ribasso competed in the framework, so they are not
    independent observations.
    """
    upper = text.upper()
    return "ACCORDO QUADRO" in upper and ("ADESIONE" in upper or "APPALTO SPECIFICO" in upper)


def _award_consistent(ribasso: float, base: float, awarded: float, safety: float | None) -> bool:
    """True if awarded is within 2% of base discounted by ribasso percent.

    Safety costs (importo_sicurezza) are not subject to the discount, so the
    variant that discounts only base - safety is accepted too.
    """
    expected = [base * (1 - ribasso / 100)]
    if safety and 0 < safety < base:
        expected.append((base - safety) * (1 - ribasso / 100) + safety)
    return any(abs(e - awarded) <= 0.02 * awarded for e in expected)


def fix_fraction_ribasso(ribasso: float, base: float | None, awarded: float | None,
                         safety: float | None = None) -> float:
    """Return ribasso * 100 when it was evidently written as a fraction (0.12 for 12%).

    Applied only when the awarded amount matches the x100 reading and not the
    literal one; ambiguous or unverifiable values are returned unchanged.
    """
    if not 0 < ribasso < 1 or not base or not awarded or awarded <= 0:
        return ribasso
    if _award_consistent(ribasso * 100, base, awarded, safety) and not _award_consistent(ribasso, base, awarded, safety):
        return ribasso * 100
    return ribasso


def iter_zip_csv(zip_path: Path, required: list[str]):
    """Yield rows (dict, lower-case keys) from the first CSV in a zip, streaming."""
    with zipfile.ZipFile(zip_path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"No CSV inside {zip_path}")
        with archive.open(members[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.reader(text, delimiter=";", quotechar='"')
            header = [h.strip().lower() for h in next(reader)]
            missing = [c for c in required if c not in header]
            if missing:
                raise ValueError(f"{zip_path.name}: missing columns {missing}; found {header}")
            for values in reader:
                yield dict(zip(header, values))


# Download

def dataset_urls(years: list[int], base_url: str = ANAC_DOWNLOAD_BASE_URL) -> list[tuple[str, str]]:
    """Return (file name, url) for every zip the pipeline needs."""
    base = base_url.rstrip("/")
    items = [
        ("stazioni-appaltanti_csv.zip", f"{base}/stazioni-appaltanti/filesystem/stazioni-appaltanti_csv.zip"),
        ("aggiudicazioni_csv.zip", f"{base}/aggiudicazioni/filesystem/aggiudicazioni_csv.zip"),
    ]
    for year in years:
        for month in range(1, 13):
            name = f"cig_csv_{year}_{month:02d}.zip"
            items.append((name, f"{base}/cig-{year}/filesystem/{name}"))
    return items


def _valid_zip(path: Path) -> bool:
    return path.exists() and path.stat().st_size >= MIN_ZIP_BYTES and zipfile.is_zipfile(path)


def download(url: str, dest: Path) -> bool:
    """Download url to dest, resuming a .part file. Return False if unavailable."""
    if _valid_zip(dest):
        return True
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
            if "zip" not in resp.headers.get("Content-Type", "") and resp.status != 206:
                print(f"WARN {dest.name}: not a zip ({resp.headers.get('Content-Type')}), skipped")
                return False
            mode = "ab" if resp.status == 206 else "wb"
            expected = resp.headers.get("Content-Length")
            expected_total = int(expected) + (offset if mode == "ab" else 0) if expected else None
            with open(part, mode) as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and zipfile.is_zipfile(part):
            expected_total = part.stat().st_size  # already complete
        else:
            print(f"WARN {dest.name}: HTTP {exc.code}, skipped")
            return False
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        print(f"WARN {dest.name}: {exc}; partial kept for resume")
        return False
    size = part.stat().st_size
    if expected_total is not None and size != expected_total:
        print(f"WARN {dest.name}: size {size} != expected {expected_total}; partial kept")
        return False
    if size < MIN_ZIP_BYTES or not zipfile.is_zipfile(part):
        print(f"WARN {dest.name}: invalid zip ({size} bytes), discarded")
        part.unlink()
        return False
    os.replace(part, dest)
    return True


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download_all(years: list[int], data_dir: Path) -> list[str]:
    """Download every needed zip; update the manifest. Return names that failed."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []
    for name, url in dataset_urls(years):
        dest = data_dir / name
        if not download(url, dest):
            failed.append(name)
            continue
        size = dest.stat().st_size
        entry = manifest.get(name)
        if not entry or entry.get("size") != size:
            manifest[name] = {"url": url, "size": size, "sha256": sha256_of(dest)}
            print(f"ok {name} {size / 1e6:.1f} MB")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return failed


# Ingestion

def load_authorities(zip_path: Path) -> dict[str, tuple[str, str]]:
    """Map codice_fiscale -> (natura giuridica, provincia). Active rows win."""
    authorities: dict[str, tuple[str, str]] = {}
    for row in iter_zip_csv(zip_path, AUTHORITY_COLUMNS):
        cf = row["codice_fiscale"].strip()
        if cf and (cf not in authorities or row.get("stato", "").upper() == "ATTIVO"):
            authorities[cf] = (row["natura_giuridica_descrizione"].strip(), row["provincia_nome"].strip())
    return authorities


def load_cigs(zip_paths: list[Path], cpv_prefixes: list[str], counts: dict) -> dict[str, dict]:
    """Keep competitive, positive-amount CIG lots whose CPV matches a prefix."""
    cigs: dict[str, dict] = {}
    for zip_path in zip_paths:
        for row in iter_zip_csv(zip_path, CIG_COLUMNS):
            counts["cig_rows"] += 1
            cpv = row["cod_cpv"].strip()
            if not cpv.startswith(tuple(cpv_prefixes)):
                continue
            counts["cig_cpv_match"] += 1
            procedure = row["tipo_scelta_contraente"].strip().upper()
            if any(marker in procedure for marker in NON_COMPETITIVE_MARKERS):
                continue
            counts["cig_competitive"] += 1
            base = parse_decimal(row["importo_lotto"])
            if base is None or base <= 0:
                continue
            counts["cig_positive_amount"] += 1
            if is_framework_call_off(f"{row['oggetto_gara']} {row['oggetto_lotto']}"):
                continue
            counts["cig_not_call_off"] += 1
            cig = row["cig"].strip()
            # One row per CIG/CPV pair: the first seen wins unless a later one is the prevalent CPV.
            if cig in cigs and row.get("flag_prevalente", "").strip() not in ("1", "1.0"):
                continue
            region = row["sezione_regionale"].strip().upper().removeprefix(REGION_PREFIX)
            cigs[cig] = {
                "cig": cig,
                "oggetto": (row["oggetto_lotto"] or row["oggetto_gara"]).strip(),
                "cpv": cpv,
                "descrizione_cpv": row["descrizione_cpv"].strip(),
                "tipo_procedura": procedure,
                "importo_base": base,
                "importo_sicurezza": parse_decimal(row["importo_sicurezza"]),
                "ente_cf": row["cf_amministrazione_appaltante"].strip(),
                "ente_nome": row["denominazione_amministrazione_appaltante"].strip(),
                "regione": None if region in ("", UNKNOWN_REGION) else region,
                "provincia": row["provincia"].strip(),
                "data_pubblicazione": row["data_pubblicazione"].strip()[:10],
            }
    counts["cig_unique"] = len(cigs)
    return cigs


def join_awards(zip_path: Path, cigs: dict[str, dict], authorities: dict, counts: dict) -> list[dict]:
    """Stream awards, keep informative ones for known CIGs, attach authority data."""
    best: dict[str, dict] = {}
    for row in iter_zip_csv(zip_path, AWARD_COLUMNS):
        counts["award_rows"] += 1
        cig = row["cig"].strip()
        if cig not in cigs:
            continue
        counts["award_cig_match"] += 1
        if row["esito"].strip().upper() != "AGGIUDICATA":
            continue
        counts["award_aggiudicata"] += 1
        ribasso = parse_decimal(row["ribasso_aggiudicazione"])
        if ribasso is None or not 0 < ribasso < 100:
            continue
        counts["award_ribasso_valid"] += 1
        award_date = row["data_aggiudicazione_definitiva"].strip()[:10]
        # Several award records per CIG are possible: keep the most recent.
        if cig in best and best[cig]["data_aggiudicazione"] >= award_date:
            continue
        offers = parse_int(row["numero_offerte_ammesse"])
        if offers is None:
            offers = parse_int(row.get("num_imprese_offerenti"))
        best[cig] = {
            "criterio": row["criterio_aggiudicazione"].strip(),
            "ribasso": ribasso,
            "importo_aggiudicazione": parse_decimal(row["importo_aggiudicazione"]),
            "n_offerte": offers,
            "data_aggiudicazione": award_date,
        }

    tenders = []
    for cig, award in best.items():
        record = {**cigs[cig], **award}
        fixed = fix_fraction_ribasso(record["ribasso"], record["importo_base"],
                                     record["importo_aggiudicazione"], record["importo_sicurezza"])
        if fixed != record["ribasso"]:
            counts["ribasso_fraction_fixed"] += 1
            record["ribasso"] = fixed
        natura, auth_province = authorities.get(record["ente_cf"], ("", ""))
        record["ente_natura"] = natura
        record["provincia"] = record["provincia"] or auth_province
        year = record["data_pubblicazione"][:4]
        record["anno"] = int(year) if year.isdigit() else None
        tenders.append(record)
    counts["tenders"] = len(tenders)
    return tenders


def write_db(tenders: list[dict], db_path: Path) -> None:
    """Write the tenders table to a temp file, then atomically replace db_path."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute(
            "CREATE TABLE tenders ("
            "cig TEXT PRIMARY KEY, oggetto TEXT, cpv TEXT, descrizione_cpv TEXT, "
            "tipo_procedura TEXT, criterio TEXT, importo_base REAL, importo_sicurezza REAL, "
            "ribasso REAL, importo_aggiudicazione REAL, n_offerte INTEGER, ente_cf TEXT, "
            "ente_nome TEXT, ente_natura TEXT, regione TEXT, provincia TEXT, "
            "data_pubblicazione TEXT, data_aggiudicazione TEXT, anno INTEGER)"
        )
        placeholders = ",".join("?" * len(TENDER_COLUMNS))
        conn.executemany(
            f"INSERT INTO tenders ({','.join(TENDER_COLUMNS)}) VALUES ({placeholders})",
            ([t[c] for c in TENDER_COLUMNS] for t in tenders),
        )
        for column in ("cpv", "regione", "anno"):
            conn.execute(f"CREATE INDEX idx_tenders_{column} ON tenders({column})")
        conn.commit()
    except BaseException:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_path, db_path)


def build_tenders_db(
    cig_zips: list[Path],
    awards_zip: Path,
    authorities_zip: Path,
    db_path: Path,
    cpv_prefixes: list[str],
) -> dict:
    """Run filter + join + write. Return per-step counts."""
    counts: dict[str, int] = {k: 0 for k in (
        "cig_rows", "cig_cpv_match", "cig_competitive", "cig_positive_amount", "cig_not_call_off",
        "award_rows", "award_cig_match", "award_aggiudicata", "award_ribasso_valid", "ribasso_fraction_fixed",
    )}
    authorities = load_authorities(authorities_zip)
    counts["authorities"] = len(authorities)
    cigs = load_cigs(cig_zips, cpv_prefixes, counts)
    tenders = join_awards(awards_zip, cigs, authorities, counts)
    write_db(tenders, db_path)
    return counts


def year_summary(db_path: Path) -> list[tuple[int, int, float]]:
    """Return (anno, rows, median ribasso) per year."""
    conn = sqlite3.connect(db_path)
    try:
        by_year: dict[int, list[float]] = {}
        for anno, ribasso in conn.execute("SELECT anno, ribasso FROM tenders"):
            by_year.setdefault(anno, []).append(ribasso)
    finally:
        conn.close()
    return [(y, len(v), statistics.median(v)) for y, v in sorted(by_year.items(), key=lambda kv: kv[0] or 0)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and ingest ANAC tender open data.")
    parser.add_argument("--years", default=",".join(map(str, TENDERS_YEARS)))
    parser.add_argument("--cpv", default=",".join(TENDERS_CPV_PREFIXES))
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    years = [int(y) for y in args.years.split(",") if y.strip()]
    cpv_prefixes = [c.strip() for c in args.cpv.split(",") if c.strip()]
    data_dir = Path(TENDERS_DATA_DIR)

    if not args.skip_download:
        failed = download_all(years, data_dir)
        if failed:
            print(f"WARN unavailable files: {', '.join(failed)}")

    cig_zips = [p for y in years for p in sorted(data_dir.glob(f"cig_csv_{y}_*.zip")) if _valid_zip(p)]
    awards_zip = data_dir / "aggiudicazioni_csv.zip"
    authorities_zip = data_dir / "stazioni-appaltanti_csv.zip"
    if not cig_zips or not _valid_zip(awards_zip) or not _valid_zip(authorities_zip):
        print("ERROR missing input zips; run without --skip-download")
        return 1
    print(f"Ingesting {len(cig_zips)} CIG files, CPV prefixes {cpv_prefixes}")

    counts = build_tenders_db(cig_zips, awards_zip, authorities_zip, Path(TENDERS_DB_PATH), cpv_prefixes)
    for key, value in counts.items():
        print(f"{key:>22}: {value}")
    for anno, rows, median in year_summary(Path(TENDERS_DB_PATH)):
        print(f"anno {anno}: {rows} rows, median ribasso {median:.3f}%")
    print(f"Written {TENDERS_DB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
