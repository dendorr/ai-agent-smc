"""Smoke tests for scripts/datasets/fetch_anac.py.

Fixtures are tiny synthetic zips built in tmp_path: fake CIGs, fake entities,
no network.
"""

import os
import sqlite3
import sys
import zipfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from datasets import fetch_anac as fa  # noqa: E402


def make_zip(path, header, rows):
    lines = [";".join(f'"{h}"' for h in header)]
    for row in rows:
        lines.append(";".join("" if v == "" else f'"{v}"' for v in row))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(path.stem + ".csv", "\n".join(lines) + "\n")
    return path


CIG_HEADER = [
    "CIG", "oggetto_gara", "oggetto_lotto", "importo_lotto", "IMPORTO_SICUREZZA",
    "tipo_scelta_contraente", "cod_cpv", "descrizione_cpv", "cf_amministrazione_appaltante",
    "denominazione_amministrazione_appaltante", "sezione_regionale", "provincia",
    "data_pubblicazione", "flag_prevalente",
]
AWARD_HEADER = [
    "cig", "data_aggiudicazione_definitiva", "esito", "criterio_aggiudicazione",
    "numero_offerte_ammesse", "importo_aggiudicazione", "ribasso_aggiudicazione",
    "num_imprese_offerenti",
]
AUTH_HEADER = ["codice_fiscale", "denominazione", "natura_giuridica_descrizione", "provincia_nome", "stato"]


def cig_row(cig, cpv="45000000-7", procedure="PROCEDURA APERTA", importo="100000.0",
            gara="GARA TEST", region="SEZIONE REGIONALE REGIONE FINTA"):
    return [cig, gara, "LOTTO " + cig, importo, "1.000,50", procedure, cpv, "LAVORI TEST",
            "CF0001", "ENTE FINTO", region, "", "2024-03-15", "1"]


@pytest.fixture
def fixtures(tmp_path):
    cig = make_zip(tmp_path / "cig_csv_2024_01.zip", CIG_HEADER, [
        cig_row("FAKE000001"),                                     # kept, comma ribasso
        cig_row("FAKE000002"),                                     # kept, dot ribasso
        cig_row("FAKE000003"),                                     # ribasso 0 -> out
        cig_row("FAKE000004"),                                     # ribasso empty -> out
        cig_row("FAKE000005"),                                     # ribasso >100 -> out
        cig_row("FAKE000006"),                                     # not aggiudicata -> out
        cig_row("FAKE000007", cpv="33600000-6"),                   # wrong CPV
        cig_row("FAKE000008", procedure="AFFIDAMENTO DIRETTO"),    # non competitive
        cig_row("FAKE000009", procedure="ADESIONE A CONVENZIONE"),  # non competitive
        cig_row("FAKE000010", importo="0"),                        # zero amount
        cig_row("FAKE000011", gara="Adesione Accordo Quadro lotto 3"),  # framework call-off
        cig_row("FAKE000012", gara="ACCORDO QUADRO MANUTENZIONE",       # framework itself: kept
                region="SEZIONE REGIONALE NON CLASSIFICATO"),
    ])
    awards = make_zip(tmp_path / "aggiudicazioni_csv.zip", AWARD_HEADER, [
        ["FAKE000001", "2024-06-01", "AGGIUDICATA", "MINOR PREZZO", "5", "90000,00", "12,345", ""],
        ["FAKE000002", "2024-06-02", "AGGIUDICATA", "OEPV", "", "80000.0", "20.5", "3"],
        ["FAKE000003", "2024-06-03", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "0", ""],
        ["FAKE000004", "2024-06-04", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "", ""],
        ["FAKE000005", "2024-06-05", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "150", ""],
        ["FAKE000006", "2024-06-06", "NON AGGIUDICATA", "MINOR PREZZO", "2", "100000", "10", ""],
        ["FAKE000007", "2024-06-07", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "10", ""],
        ["FAKE000011", "2024-06-09", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "10", ""],
        ["FAKE000012", "2024-06-10", "AGGIUDICATA", "MINOR PREZZO", "4", "100000", "18,5", ""],
        ["FAKE999999", "2024-06-08", "AGGIUDICATA", "MINOR PREZZO", "2", "100000", "10", ""],
    ])
    auth = make_zip(tmp_path / "stazioni-appaltanti_csv.zip", AUTH_HEADER, [
        ["CF0001", "ENTE FINTO", "OLD NATURA", "OLDPROV", "CESSATO"],
        ["CF0001", "ENTE FINTO", "COMUNE", "PROVINCIA FINTA", "ATTIVO"],
    ])
    return cig, awards, auth


@pytest.mark.parametrize("raw,expected", [
    ("12,345", 12.345), ("20.5", 20.5), ("1.234,56", 1234.56), ("1,234.56", 1234.56),
    ("", None), ("  ", None), (None, None), ("abc", None), ("0", 0.0),
])
def test_parse_decimal(raw, expected):
    assert fa.parse_decimal(raw) == expected


def test_filter_and_join(fixtures, tmp_path):
    cig, awards, auth = fixtures
    db = tmp_path / "out" / "tenders.sqlite"
    counts = fa.build_tenders_db([cig], awards, auth, db, ["45"])

    assert counts["cig_rows"] == 12
    assert counts["cig_cpv_match"] == 11
    assert counts["cig_competitive"] == 9
    assert counts["cig_positive_amount"] == 8
    assert counts["cig_not_call_off"] == 7
    assert counts["award_cig_match"] == 7
    assert counts["award_aggiudicata"] == 6
    assert counts["tenders"] == 3

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = {r["cig"]: r for r in conn.execute("SELECT * FROM tenders")}
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    conn.close()

    assert set(rows) == {"FAKE000001", "FAKE000002", "FAKE000012"}
    assert rows["FAKE000012"]["regione"] is None
    first = rows["FAKE000001"]
    assert first["ribasso"] == pytest.approx(12.345)
    assert first["importo_aggiudicazione"] == 90000.0
    assert first["importo_sicurezza"] == pytest.approx(1000.5)
    assert first["n_offerte"] == 5
    assert first["ente_natura"] == "COMUNE"
    assert first["provincia"] == "PROVINCIA FINTA"
    assert first["regione"] == "REGIONE FINTA"
    assert first["anno"] == 2024
    assert rows["FAKE000002"]["n_offerte"] == 3  # falls back to num_imprese_offerenti
    assert {"idx_tenders_cpv", "idx_tenders_regione", "idx_tenders_anno"} <= indexes


@pytest.mark.parametrize("text,expected", [
    ("ADESIONE ACCORDO QUADRO LOTTO 9", True),
    ("Affidamento appalto specifico n. 16 nell'ambito dell'accordo quadro", True),
    ("ACCORDO QUADRO PER LAVORI DI MANUTENZIONE", False),
    ("ADESIONE A CONVENZIONE", False),
])
def test_is_framework_call_off(text, expected):
    assert fa.is_framework_call_off(text) is expected


def test_missing_column_fails_loudly(tmp_path):
    bad = make_zip(tmp_path / "bad.zip", ["cig", "oggetto_gara"], [["FAKE1", "X"]])
    with pytest.raises(ValueError, match="missing columns"):
        list(fa.iter_zip_csv(bad, fa.CIG_COLUMNS))


def test_atomic_write_keeps_old_db_on_failure(tmp_path):
    db = tmp_path / "tenders.sqlite"
    fa.write_db([], db)
    sqlite3.connect(db).execute("SELECT count(*) FROM tenders").fetchone()

    with pytest.raises(KeyError):
        fa.write_db([{"cig": "FAKE1"}], db)  # incomplete record aborts mid-write

    assert db.exists()
    assert not db.with_name(db.name + ".tmp").exists()
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT count(*) FROM tenders").fetchone()[0] == 0
    conn.close()


@pytest.mark.parametrize("ribasso,base,awarded,safety,expected", [
    (0.12, 100_000.0, 88_000.0, None, 12.0),       # fraction: 12% matches, 0.12% does not
    (0.12, 100_000.0, 99_880.0, None, 0.12),       # genuine 0.12%
    (0.01, 100_000.0, 99_000.5, None, 0.01),       # ambiguous within 2%: left as is
    (0.5, 100_000.0, 70_000.0, None, 0.5),         # neither reading matches: left as is
    (0.10, 110_000.0, 100_000.0, 10_000.0, 10.0),  # discount applies to base - safety only
    (0.12, 100_000.0, None, None, 0.12),           # no awarded amount: unverifiable
    (12.0, 100_000.0, 88_000.0, None, 12.0),       # already a percentage
])
def test_fix_fraction_ribasso(ribasso, base, awarded, safety, expected):
    assert fa.fix_fraction_ribasso(ribasso, base, awarded, safety) == pytest.approx(expected)


def test_fraction_fix_counted(fixtures, tmp_path):
    cig, _, auth = fixtures
    awards = make_zip(tmp_path / "aggiudicazioni_csv.zip", AWARD_HEADER, [
        ["FAKE000001", "2024-06-01", "AGGIUDICATA", "MINOR PREZZO", "5", "88000", "0,12", ""],
        ["FAKE000002", "2024-06-02", "AGGIUDICATA", "MINOR PREZZO", "5", "99880", "0,12", ""],
    ])
    db = tmp_path / "frac.sqlite"
    counts = fa.build_tenders_db([cig], awards, auth, db, ["45"])
    assert counts["ribasso_fraction_fixed"] == 1
    conn = sqlite3.connect(db)
    got = dict(conn.execute("SELECT cig, ribasso FROM tenders"))
    conn.close()
    assert got["FAKE000001"] == pytest.approx(12.0)
    assert got["FAKE000002"] == pytest.approx(0.12)
