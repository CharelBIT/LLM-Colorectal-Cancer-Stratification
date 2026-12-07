# -*- coding: utf-8 -*-
"""Calculate ESMO risk groups from structured rectal MRI extraction files.

Default inputs are the three *_FE.xlsx files in this folder. Each output keeps
only two columns: patient_id and ESMO.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


HERE = Path(__file__).resolve().parent

DEFAULT_INPUTS = [
    HERE / "ollama-qwen3-8b_FE.xlsx",
    HERE / "ollama-deepseek-r1-8b_FE.xlsx",
    HERE / "deepseek-reasoner_FE.xlsx",
]

REQUIRED_COLUMNS = [
    "patient_id",
    "肿瘤的位置",
    "肿瘤浸润深度",
    "直肠系膜内淋巴结评估",
    "直肠系膜外淋巴结评估",
    "CRM受累情况",
    "EMVI受累情况",
]

BLANK_AS_FALSE_COLUMNS = {
    "直肠系膜内淋巴结评估",
    "直肠系膜外淋巴结评估",
    "CRM受累情况",
    "EMVI受累情况",
}


def text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def has_positive(value: object, *, blank_as_false: bool = False) -> bool:
    return yes_no_unknown(value, blank_as_false=blank_as_false) is True


def yes_no_unknown(value: object, *, blank_as_false: bool = False) -> bool | None:
    s = text(value)
    if not s:
        return False if blank_as_false else None

    lower = s.lower()
    if lower in {"yes", "positive", "true", "1", "1.0", "n1", "n2"}:
        return True
    if lower in {"no", "negative", "false", "none", "nan", "na", "n/a", "0", "0.0", "n0"}:
        return False

    negative_terms = ("无", "未见", "未发现", "阴性", "否")
    positive_terms = ("有", "阳性", "受累", "受侵", "侵犯", "可疑", "N1", "N2")
    if any(term in s for term in negative_terms):
        return False
    if any(term in s for term in positive_terms):
        return True
    return None


def feature_state(row: pd.Series, column: str) -> bool | None:
    return yes_no_unknown(row.get(column), blank_as_false=column in BLANK_AS_FALSE_COLUMNS)


def extract_t_stage(row: pd.Series, use_report_fallback: bool = True) -> str:
    stage_text = text(row.get("肿瘤浸润深度")).upper().replace(" ", "")
    encoded_stage_map = {
        "1": "T1",
        "1.0": "T1",
        "2": "T2",
        "2.0": "T2",
        "3": "T3",
        "3.0": "T3",
        "4": "T4",
        "4.0": "T4",
    }
    if stage_text in encoded_stage_map:
        return encoded_stage_map[stage_text]
    if stage_text in {"", "0", "0.0", "NONE", "NAN", "NA", "N/A"}:
        stage_text = ""

    match = re.search(r"T\s*([1-4])\s*([a-dA-D]?)", stage_text)
    if match:
        return f"T{match.group(1)}{match.group(2).lower()}"

    if not use_report_fallback:
        return ""

    report = text(row.get("Report"))
    if not report:
        return ""

    t4_patterns = (
        r"腹膜返折.{0,12}(受累|受侵|侵犯)",
        r"(受累|受侵|侵犯).{0,12}腹膜返折",
        r"乙状结肠.{0,12}(受累|受侵|侵犯)",
        r"(受累|受侵|侵犯).{0,12}乙状结肠",
        r"(侵犯|受侵).{0,12}(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊)",
        r"(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊).{0,12}(受侵|侵犯)",
    )
    if any(re.search(pattern, report) for pattern in t4_patterns):
        return "T4"

    t3_terms = (
        "累及管壁全层",
        "肠壁全层",
        "浆膜面毛糙",
        "浆膜面不光滑",
        "突破肌层",
        "肌层连续性欠佳",
        "系膜脂肪间隙模糊",
        "直肠周围脂肪间隙模糊",
        "邻近系膜脂肪间隙模糊",
        "外膜",
    )
    if any(term in report for term in t3_terms):
        return "T3"

    t2_terms = ("累及固有肌层", "侵犯固有肌层", "累及肌层", "侵犯肌层")
    if any(term in report for term in t2_terms):
        return "T2"

    t1_terms = ("黏膜下", "粘膜下", "局限于黏膜", "局限于粘膜")
    if any(term in report for term in t1_terms):
        return "T1"

    return ""


def parse_anorectal_distance_cm(report: str) -> float | None:
    patterns = (
        r"(?:距肛缘|距肛门|距离肛门|距离肛缘|下缘距肛缘|下缘距肛门|下缘距离肛门|下缘距离肛缘)"
        r"约?\s*([0-9]+(?:\.[0-9]+)?)\s*(cm|厘米|mm|毫米)",
    )
    for pattern in patterns:
        match = re.search(pattern, report, flags=re.IGNORECASE)
        if not match:
            continue
        value = float(match.group(1))
        unit = match.group(2).lower()
        return value / 10.0 if unit in {"mm", "毫米"} else value
    return None


def low_tumor_state(row: pd.Series, use_report_fallback: bool = True) -> bool | None:
    location = text(row.get("肿瘤的位置"))
    encoded_location_map = {
        "1": False,
        "1.0": False,
        "2": False,
        "2.0": False,
        "3": True,
        "3.0": True,
        "4": False,
        "4.0": False,
        "5": True,
        "5.0": True,
        "6": True,
        "6.0": True,
        "7": False,
        "7.0": False,
    }
    if location in encoded_location_map:
        return encoded_location_map[location]
    if location.lower() in {"none", "nan", "na", "n/a", "0", "0.0"}:
        location = ""

    if any(term in location for term in ("下段", "低位", "肛管", "中下段", "直肠全段", "全段")):
        return True
    if location and any(term in location for term in ("上段", "中段", "中上段", "乙状结肠交界区")):
        return False

    if not use_report_fallback:
        return None

    report = text(row.get("Report"))
    if any(term in report for term in ("直肠下段", "低位直肠", "累及肛管", "中下段")):
        return True
    if any(term in report for term in ("直肠上段", "直肠中段", "中上段", "直肠乙状结肠交界区")):
        return False

    distance_cm = parse_anorectal_distance_cm(report)
    if distance_cm is not None:
        return distance_cm <= 5.0
    return None


def is_low_tumor(row: pd.Series, use_report_fallback: bool = True) -> bool:
    return low_tumor_state(row, use_report_fallback=use_report_fallback) is True


def high_t_stage_state(t_stage: str) -> bool | None:
    if not t_stage:
        return None
    if t_stage in {"T4", "T4b", "T4c", "T4d"}:
        return True
    return False


def intermediate_by_low_t_state(row: pd.Series, t_stage: str, use_report_fallback: bool) -> bool | None:
    if t_stage not in {"T2", "T3", "T3a", "T3b", "T3c", "T3d"}:
        return False
    low_state = low_tumor_state(row, use_report_fallback=use_report_fallback)
    if low_state is None:
        return None
    return low_state


def classify_esmo(row: pd.Series, use_report_fallback: bool = True) -> str:
    t_stage = extract_t_stage(row, use_report_fallback=use_report_fallback)

    high_states = [
        feature_state(row, "CRM受累情况"),
        feature_state(row, "EMVI受累情况"),
        feature_state(row, "直肠系膜外淋巴结评估"),
        high_t_stage_state(t_stage),
    ]
    if any(state is True for state in high_states):
        return "高危"
    if any(state is None for state in high_states):
        return "None"

    intermediate_states = [
        feature_state(row, "直肠系膜内淋巴结评估"),
        t_stage in {"T3c", "T3d", "T4a"} if t_stage else None,
        intermediate_by_low_t_state(row, t_stage, use_report_fallback),
    ]
    if any(state is True for state in intermediate_states):
        return "中危"
    if any(state is None for state in intermediate_states):
        return "None"

    return "低危"


def default_output_path(input_path: Path, output_dir: Path | None) -> Path:
    stem = input_path.stem
    for suffix in ("_FE_encode", "_FE"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    filename = f"{stem}_ESMO.xlsx"
    return (output_dir or input_path.parent) / filename


def validate_columns(df: pd.DataFrame, input_path: Path) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{input_path} missing required columns: {missing}")


def process_file(input_path: Path, output_dir: Path | None, use_report_fallback: bool) -> Path:
    df = pd.read_excel(input_path)
    validate_columns(df, input_path)
    result = pd.DataFrame(
        {
            "patient_id": df["patient_id"],
            "ESMO": df.apply(classify_esmo, axis=1, use_report_fallback=use_report_fallback),
        }
    )

    output_path = default_output_path(input_path, output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_excel(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate ESMO risk groups from FE Excel files.")
    parser.add_argument("inputs", nargs="*", type=Path, help="Input *_FE.xlsx files. Defaults to the three validation FE files.")
    parser.add_argument("-o", "--output-dir", type=Path, help="Directory for output Excel files. Defaults to each input folder.")
    parser.add_argument(
        "--no-report-fallback",
        action="store_true",
        help="Use only structured fields; do not use Report text to fill missing tumor location/T stage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs: Iterable[Path] = args.inputs or DEFAULT_INPUTS
    output_dir = args.output_dir.resolve() if args.output_dir else None
    use_report_fallback = not args.no_report_fallback

    for input_path in inputs:
        input_path = input_path.resolve()
        output_path = process_file(input_path, output_dir, use_report_fallback)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
