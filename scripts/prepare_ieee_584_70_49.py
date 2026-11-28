from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ieee_584_70_49"
GAS_COLUMNS = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
LABEL_NAMES = {
    0: "Normal",
    1: "PD",
    2: "D1",
    3: "D2",
    4: "T1",
    5: "T2",
    6: "T3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def vector_key(frame: pd.DataFrame) -> list[tuple[float, ...]]:
    normalized = (
        frame[GAS_COLUMNS]
        .apply(pd.to_numeric, errors="raise")
        .round(12)
    )
    return [
        tuple(float(value) for value in row)
        for row in normalized.itertuples(index=False, name=None)
    ]


def main() -> None:
    raw_train = DATA_DIR / "DGA_train.xlsx"
    raw_test = DATA_DIR / "DGA_test_unseen.xlsx"
    raw_iec = DATA_DIR / "IEC_TC_10_data.xlsx"

    train = pd.read_excel(raw_train)
    test = pd.read_excel(raw_test)
    iec = pd.read_excel(raw_iec)
    expected_columns = GAS_COLUMNS + ["Fault class"]
    for name, frame, expected_rows in [
        ("train", train, 584),
        ("test", test, 70),
        ("iec", iec, 49),
    ]:
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"Unexpected {name} columns: {list(frame.columns)}"
            )
        if len(frame) != expected_rows:
            raise ValueError(
                f"Unexpected {name} row count: {len(frame)} != {expected_rows}"
            )
        if frame.isna().any().any():
            raise ValueError(f"{name} contains missing values.")

    train_clean = train.drop_duplicates(ignore_index=True)
    train_clean.to_csv(
        DATA_DIR / "DGA_train_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test.to_csv(
        DATA_DIR / "DGA_test_unseen.csv",
        index=False,
        encoding="utf-8-sig",
    )
    iec.to_csv(
        DATA_DIR / "IEC_TC_10_data.csv",
        index=False,
        encoding="utf-8-sig",
    )

    train_vectors = vector_key(train_clean)
    test_vectors = vector_key(test)
    iec_vectors = vector_key(iec)
    test_vector_set = set(test_vectors)
    train_vector_set = set(train_vectors)

    conflicts = []
    train_lookup: dict[tuple[float, ...], list[int]] = {}
    for key, label in zip(
        train_vectors,
        train_clean["Fault class"],
        strict=True,
    ):
        train_lookup.setdefault(key, []).append(int(label))
    for index, (key, label) in enumerate(
        zip(test_vectors, test["Fault class"], strict=True),
        start=2,
    ):
        if key in train_lookup:
            seen = sorted(set(train_lookup[key] + [int(label)]))
            if len(seen) > 1:
                conflicts.append(
                    {
                        "test_excel_row": index,
                        "gas_vector": list(key),
                        "test_label": int(label),
                        "train_labels": train_lookup[key],
                    }
                )

    audit = {
        "source_doi": "10.21227/27vy-h479",
        "license": "CC BY 4.0",
        "label_names": LABEL_NAMES,
        "raw_files": {
            path.name: {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in (raw_train, raw_test, raw_iec)
        },
        "rows": {
            "train_raw": len(train),
            "train_clean": len(train_clean),
            "test": len(test),
            "iec": len(iec),
        },
        "label_counts": {
            "train_clean": {
                int(label): int(count)
                for label, count in train_clean["Fault class"].value_counts().sort_index().items()
            },
            "test": {
                int(label): int(count)
                for label, count in test["Fault class"].value_counts().sort_index().items()
            },
            "iec": {
                int(label): int(count)
                for label, count in iec["Fault class"].value_counts().sort_index().items()
            },
        },
        "duplicates": {
            "train_raw_fully_duplicated_extra_rows": int(train.duplicated().sum()),
            "train_clean_fully_duplicated_extra_rows": int(train_clean.duplicated().sum()),
            "train_clean_duplicate_gas_extra_rows": int(
                train_clean.duplicated(subset=GAS_COLUMNS).sum()
            ),
            "test_duplicate_gas_extra_rows": int(test.duplicated(subset=GAS_COLUMNS).sum()),
            "iec_duplicate_gas_extra_rows": int(iec.duplicated(subset=GAS_COLUMNS).sum()),
        },
        "overlap": {
            "unique_gas_vectors_train_test": len(
                train_vector_set & test_vector_set
            ),
            "test_rows_with_vector_in_train": sum(
                vector in train_vector_set for vector in test_vectors
            ),
            "test_rows_with_conflicting_label": len(conflicts),
            "conflicts": conflicts,
            "unique_gas_vectors_train_iec": len(
                train_vector_set & set(iec_vectors)
            ),
        },
        "cleaning_rule": (
            "Only fully identical train rows were removed. Gas-vector duplicates, "
            "including conflicting labels, remain in the data. Experiments use "
            "StratifiedGroupKFold keyed by the five-gas vector."
        ),
    }
    (DATA_DIR / "DATA_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
