from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GAS_COLUMNS = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
OUTPUT_DIR = ROOT / "data/additional/gitee_transformer_fault_diagnoser"
SOURCE_FILE = OUTPUT_DIR / "DGA_data.xlsx"
RAW_FILE = OUTPUT_DIR / "电力变压器油气原数据.xlsx"
OUTPUT_CSV = OUTPUT_DIR / "candidate_dga_6class.csv"
OUTPUT_AUDIT = OUTPUT_DIR / "DATA_AUDIT.json"

EXISTING_FILES = {
    "train582": ROOT / "data/ieee_584_70_49/DGA_train_clean.csv",
    "test70": ROOT / "data/ieee_584_70_49/DGA_test_unseen.csv",
    "iec49": ROOT / "data/ieee_584_70_49/IEC_TC_10_data.csv",
    "old201": ROOT / "data/transformer_dga_ieee_201.csv",
}

LABEL_MAP = {
    "正常": 0,
    "局部放电": 1,
    "低能放电": 2,
    "火花放电": 2,
    "高能放电": 3,
    "电弧放电": 3,
    "中低温过热": 4,
    "高温过热": 5,
}
CLASS_NAMES = {
    0: "Normal",
    1: "PD",
    2: "D1",
    3: "D2",
    4: "T_lowmid",
    5: "T3",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector_key(row: pd.Series) -> tuple[float, ...]:
    return tuple(float(round(float(row[column]), 8)) for column in GAS_COLUMNS)


def read_vectors(path: Path) -> set[tuple[float, ...]]:
    frame = pd.read_csv(path)
    return {vector_key(row) for _, row in frame[GAS_COLUMNS].iterrows()}


def main() -> None:
    frame = pd.read_excel(SOURCE_FILE)
    if list(frame.columns[:7]) != GAS_COLUMNS + ["fault_type", "fault_location"]:
        raise ValueError(f"Unexpected source columns: {list(frame.columns)}")
    frame["_source_row"] = frame.index + 2
    frame["_vector"] = frame.apply(vector_key, axis=1)
    frame["_mapped"] = frame["fault_type"].map(LABEL_MAP)
    if frame["_mapped"].isna().any():
        raise ValueError(
            f"Unmapped labels: {frame.loc[frame['_mapped'].isna(), 'fault_type'].unique()}"
        )

    existing_vectors: dict[str, set[tuple[float, ...]]] = {}
    existing_union: set[tuple[float, ...]] = set()
    for name, path in EXISTING_FILES.items():
        vectors = read_vectors(path)
        existing_vectors[name] = vectors
        existing_union |= vectors

    overlap_mask = frame["_vector"].isin(existing_union)
    nonoverlap = frame.loc[~overlap_mask].copy()
    candidate_rows = []
    conflicts = []
    for vector, group in nonoverlap.groupby("_vector", sort=False):
        mapped_labels = sorted(set(int(value) for value in group["_mapped"]))
        if len(mapped_labels) > 1:
            conflicts.append(
                {
                    "gas_vector": list(vector),
                    "original_labels": sorted(group["fault_type"].unique().tolist()),
                    "mapped_classes": mapped_labels,
                    "source_rows": group["_source_row"].tolist(),
                }
            )
            continue
        first = group.iloc[0]
        candidate_rows.append(
            {
                "source": "gitee/lcoy/transformer-fault-diagnoser",
                "source_row": int(first["_source_row"]),
                **{column: float(first[column]) for column in GAS_COLUMNS},
                "original_label": str(first["fault_type"]),
                "fault_class": int(first["_mapped"]),
                "label_name": CLASS_NAMES[int(first["_mapped"])],
            }
        )
    candidate = pd.DataFrame(candidate_rows)
    if set(candidate["fault_class"]) != set(CLASS_NAMES):
        raise ValueError("The candidate set does not cover all six classes.")
    candidate = candidate.sort_values(["fault_class", "source_row"]).reset_index(drop=True)
    candidate.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    overlap_by_source = {
        name: {
            "unique_vectors": len(set(frame["_vector"]) & vectors),
            "rows": int(frame["_vector"].isin(vectors).sum()),
        }
        for name, vectors in existing_vectors.items()
    }
    raw_audit = None
    if RAW_FILE.exists():
        raw = pd.read_excel(RAW_FILE, sheet_name="Sheet1")
        raw_vectors = [vector_key(row) for _, row in raw[GAS_COLUMNS].iterrows()]
        raw_groups: dict[tuple[float, ...], set[str]] = {}
        for vector, label in zip(raw_vectors, raw["故障类型"].astype(str), strict=True):
            raw_groups.setdefault(vector, set()).add(label)
        raw_audit = {
            "rows": len(raw),
            "unique_vectors": len(set(raw_vectors)),
            "duplicate_rows": len(raw) - len(set(raw_vectors)),
            "label_conflict_groups": sum(
                len(labels) > 1 for labels in raw_groups.values()
            ),
            "negative_rows": int(
                raw[GAS_COLUMNS].apply(pd.to_numeric, errors="coerce").lt(0).any(axis=1).sum()
            ),
            "label_counts": raw["故障类型"].value_counts().to_dict(),
            "used": False,
            "reason": "Label spelling variants, conflicts, and a negative gas value.",
        }

    audit = {
        "source": {
            "repository": "https://gitee.com/lcoy/transformer-fault-diagnoser",
            "retrieved": "2026-11-22",
            "repository_license": "Apache-2.0",
            "data_license": "Not separately declared; treat as candidate data until provenance is confirmed.",
            "file": str(SOURCE_FILE.relative_to(ROOT)),
            "sha256": sha256(SOURCE_FILE),
            "bytes": SOURCE_FILE.stat().st_size,
        },
        "mapping": {
            "class_names": CLASS_NAMES,
            "source_label_to_class": LABEL_MAP,
            "note": "The source has eight labels; spark/arc discharge and the two thermal groups were collapsed to six coarse classes.",
        },
        "counts": {
            "source_rows": len(frame),
            "source_unique_vectors": int(frame["_vector"].nunique()),
            "source_duplicate_rows": int(len(frame) - frame["_vector"].nunique()),
            "overlap_rows_with_existing_union": int(overlap_mask.sum()),
            "overlap_unique_vectors_with_existing_union": len(
                set(frame["_vector"]) & existing_union
            ),
            "nonoverlap_unique_vectors": int(nonoverlap["_vector"].nunique()),
            "label_conflicts_dropped": len(conflicts),
            "candidate_rows": len(candidate),
            "candidate_label_counts": candidate["label_name"].value_counts().to_dict(),
            "source_original_label_counts": frame["fault_type"].value_counts().to_dict(),
        },
        "overlap_by_existing_source": overlap_by_source,
        "dropped_conflicts": conflicts,
        "raw_oil_file": raw_audit,
        "usage_boundary": [
            "The candidate is not an independent external test because its source provenance is not formally documented.",
            "All exact five-gas-vector overlaps with the existing train, test, IEC, and old201 data were removed.",
            "Do not merge this candidate into the main training set without a taxonomy decision and source confirmation.",
            "The six-class mapping merges T1 and T2 into T_lowmid; current seven-class results are not directly comparable.",
        ],
    }
    OUTPUT_AUDIT.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
