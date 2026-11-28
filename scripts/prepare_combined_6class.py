from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/combined_6class"
GASES = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
CLASS_NAMES = {
    0: "Normal",
    1: "PD",
    2: "D1",
    3: "D2",
    4: "T_lowmid",
    5: "T3",
}
EXISTING_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_common_columns(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    output = frame.copy()
    output["source"] = source
    output["fault_class"] = output["fault_class"].astype(int)
    output["label_name"] = output["fault_class"].map(CLASS_NAMES)
    return output[GASES + ["fault_class", "label_name", "source"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ieee_train_raw = pd.read_csv(ROOT / "data/ieee_584_70_49/DGA_train_clean.csv")
    ieee_test_raw = pd.read_csv(ROOT / "data/ieee_584_70_49/DGA_test_unseen.csv")
    gitee = pd.read_csv(
        ROOT
        / "data/additional/gitee_transformer_fault_diagnoser/candidate_dga_6class.csv"
    )

    ieee_train = ieee_train_raw[GASES + ["Fault class"]].rename(
        columns={"Fault class": "fault_class"}
    )
    ieee_train["fault_class"] = ieee_train["fault_class"].map(EXISTING_MAP)
    ieee_test = ieee_test_raw[GASES + ["Fault class"]].rename(
        columns={"Fault class": "fault_class"}
    )
    ieee_test["fault_class"] = ieee_test["fault_class"].map(EXISTING_MAP)

    ieee_train = add_common_columns(ieee_train, "ieee582")
    ieee_test = add_common_columns(ieee_test, "ieee70")
    gitee = add_common_columns(gitee, "gitee437")
    combined = pd.concat([ieee_train, gitee], ignore_index=True)

    def vector_set(frame: pd.DataFrame) -> set[tuple[float, ...]]:
        return {
            tuple(float(round(float(row[column]), 8)) for column in GASES)
            for _, row in frame[GASES].iterrows()
        }

    train_vectors = vector_set(ieee_train)
    gitee_vectors = vector_set(gitee)
    test_vectors = vector_set(ieee_test)
    overlaps = {
        "ieee582_gitee437_unique_vectors": len(train_vectors & gitee_vectors),
        "ieee582_ieee70_unique_vectors": len(train_vectors & test_vectors),
        "gitee437_ieee70_unique_vectors": len(gitee_vectors & test_vectors),
    }
    if overlaps["ieee582_gitee437_unique_vectors"]:
        raise ValueError("The candidate set still overlaps the IEEE training data.")

    ieee_train.to_csv(
        OUT / "train_ieee582_6class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    gitee.to_csv(
        OUT / "train_gitee437_6class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined.to_csv(
        OUT / "train_combined1019_6class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ieee_test.to_csv(
        OUT / "test_ieee70_6class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit = {
        "class_names": CLASS_NAMES,
        "existing_7_to_6": EXISTING_MAP,
        "rows": {
            "ieee582": len(ieee_train),
            "gitee437": len(gitee),
            "combined1019": len(combined),
            "ieee70": len(ieee_test),
        },
        "class_counts": {
            "ieee582": ieee_train["label_name"].value_counts().to_dict(),
            "gitee437": gitee["label_name"].value_counts().to_dict(),
            "combined1019": combined["label_name"].value_counts().to_dict(),
            "ieee70": ieee_test["label_name"].value_counts().to_dict(),
        },
        "overlap_unique_vectors": overlaps,
        "hashes": {
            "train_combined1019_6class.csv": sha256(
                OUT / "train_combined1019_6class.csv"
            ),
            "test_ieee70_6class.csv": sha256(OUT / "test_ieee70_6class.csv"),
        },
        "caveat": [
            "Gitee437 has unverified provenance and is not an official benchmark.",
            "The IEEE70 test set was used in earlier exploratory runs and is not a blind test.",
            "T1 and T2 are merged into T_lowmid in this six-class experiment.",
        ],
    }
    (OUT / "DATA_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
