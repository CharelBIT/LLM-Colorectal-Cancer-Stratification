#!/usr/bin/env python3
"""Assign the three-tier risk category from extracted rectal MRI findings.

This is a reference implementation of the risk-stratification decision tree described
in Supplementary Material S4.2 of the manuscript (European Radiology, EURA-D-26-01296).

Provenance
----------
This file was written in December 2026 from the published rule set. It is NOT the
script that produced the rule-based predictions reported in the manuscript. Those
predictions were produced by ``calc_esmo_from_fe.py`` (June 2026), which is archived
unchanged next to this file as ``scripts/calc_esmo_from_fe.py``. ``esmo_rule.py``
re-implements the same logic with the same conventions; see "Equivalence" below for
how it was checked against the original script.

Rules (first match wins)
------------------------
1. High risk: T4, or EMVI positive, or CRM positive, or extramesorectal nodes positive.
2. Intermediate risk (if not high risk): tumour in the lower or mid-lower rectum with
   T2 or T3, or intramesorectal nodes positive.
3. Low risk (if neither applies): T1 with negative nodes, EMVI and CRM at any site, or
   T2/T3 at a non-lower site with negative nodes, EMVI and CRM.

Conventions of the implementation as evaluated
----------------------------------------------
* Missing values: an empty value or the string ``None`` for the four binary findings
  (intramesorectal nodes, extramesorectal nodes, CRM, EMVI) is scored as negative, as
  in the reference standard, where a finding not mentioned in the report is recorded
  as absent. ``None`` (unassessable) is returned only when the T category cannot be
  determined, or when a binary finding has a value that is neither positive nor
  negative.
* Original report text: when the extracted T category is missing, it is derived from
  the report text with fixed keyword rules; when the extracted tumour location is
  missing, "lower rectum" is inferred from the report text (including an anorectal
  distance of 5 cm or less). The report text is not used for the binary findings.
  Pass ``use_report_fallback=False`` (or ``--no-report-fallback``) to disable this.
* "Whole rectum", "low rectum" and "anal canal" count as lower-rectal sites for rule 2.
* T categories with a suffix: T4b, T4c and T4d count as high risk; T3c, T3d and T4a
  count as intermediate risk. No suffix was present in any extraction output used for
  the reported predictions, so these branches did not affect any reported result.

Equivalence
-----------
``esmo_rule.py`` was compared with ``calc_esmo_from_fe.py`` on every archived
extraction output available to the authors: 28 files covering the first-run,
second-run and October 2026 re-run outputs of the three models (raw and encoded) and
the reference-standard extraction, for the internal and external cohorts. Both
scripts assign the same category in all 6,384 cases, in each of the two modes (with
and without the report-text fallback): 0 differences. Running this file as a
command-line tool on the archived extraction files reproduces the archived prediction
files (225/225 external and 195/195 internal cases, for FE-Qwen+rule and
FE-DS-R+rule). The archived ``calc_esmo_from_fe.py`` is byte-identical to the script
of 19 June 2026 kept in the authors' records
(MD5 2fe480591be16cafbe092da2eca5a04e). ``tests/test_esmo_rule.py`` covers each rule on
synthetic cases. ``esmo_rule.py`` therefore does not change any reported prediction or
result; it is provided so that the rule set is readable and testable.

Usage
-----
    python scripts/esmo_rule.py features.xlsx                 # writes features_ESMO.xlsx
    python scripts/esmo_rule.py features.xlsx --no-report-fallback -o out.xlsx
    python scripts/esmo_rule.py features.csv                  # CSV input is also accepted

The input needs a ``patient_id`` column, the six feature columns named as in the P1
output (``肿瘤的位置``, ``肿瘤浸润深度``, ``直肠系膜内淋巴结评估``,
``直肠系膜外淋巴结评估``, ``CRM受累情况``, ``EMVI受累情况``) and, for the report-text
fallback, a ``Report`` column. The output keeps ``patient_id`` and a column ``ESMO``
with ``高危``, ``中危``, ``低危`` or ``None`` (unassessable), in the same format as the
archived prediction files.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

HIGH = "high"
INTERMEDIATE = "intermediate"
LOW = "low"

LABELS_ZH = {HIGH: "高危", INTERMEDIATE: "中危", LOW: "低危"}
UNASSESSABLE_ZH = "None"

FIELD_PATIENT_ID = "patient_id"
FIELD_LOCATION = "肿瘤的位置"
FIELD_DEPTH = "肿瘤浸润深度"
FIELD_MESORECTAL_NODES = "直肠系膜内淋巴结评估"
FIELD_EXTRAMESORECTAL_NODES = "直肠系膜外淋巴结评估"
FIELD_CRM = "CRM受累情况"
FIELD_EMVI = "EMVI受累情况"
FIELD_REPORT = "Report"

REQUIRED_COLUMNS = (
    FIELD_PATIENT_ID,
    FIELD_LOCATION,
    FIELD_DEPTH,
    FIELD_MESORECTAL_NODES,
    FIELD_EXTRAMESORECTAL_NODES,
    FIELD_CRM,
    FIELD_EMVI,
)

# Encoded values written by the encoding step of the original pipeline.
_ENCODED_T_CATEGORY = {
    "1": "T1", "1.0": "T1",
    "2": "T2", "2.0": "T2",
    "3": "T3", "3.0": "T3",
    "4": "T4", "4.0": "T4",
}
_BLANK_TOKENS = {"", "0", "0.0", "NONE", "NAN", "NA", "N/A"}
_T_CATEGORY_PATTERN = re.compile(r"T\s*([1-4])\s*([a-dA-D]?)")
_ENCODED_LOWER_RECTUM = {
    "1": False, "1.0": False,  # upper
    "2": False, "2.0": False,  # mid
    "3": True, "3.0": True,  # lower
    "4": False, "4.0": False,  # mid-upper
    "5": True, "5.0": True,  # mid-lower
    "6": True, "6.0": True,  # whole rectum
    "7": False, "7.0": False,  # rectosigmoid junction
}

_POSITIVE_VALUES = {"yes", "positive", "true", "1", "1.0", "n1", "n2"}
_NEGATIVE_VALUES = {"no", "negative", "false", "none", "nan", "na", "n/a", "0", "0.0", "n0"}
_NEGATIVE_TERMS = ("无", "未见", "未发现", "阴性", "否")
_POSITIVE_TERMS = ("有", "阳性", "受累", "受侵", "侵犯", "可疑", "N1", "N2")

# Report-text fallback for the T category, tested in this order.
_T4_REPORT_PATTERNS = (
    r"腹膜返折.{0,12}(受累|受侵|侵犯)",
    r"(受累|受侵|侵犯).{0,12}腹膜返折",
    r"乙状结肠.{0,12}(受累|受侵|侵犯)",
    r"(受累|受侵|侵犯).{0,12}乙状结肠",
    r"(侵犯|受侵).{0,12}(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊)",
    r"(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊).{0,12}(受侵|侵犯)",
)
_T3_REPORT_TERMS = (
    "累及管壁全层", "肠壁全层", "浆膜面毛糙", "浆膜面不光滑", "突破肌层",
    "肌层连续性欠佳", "系膜脂肪间隙模糊", "直肠周围脂肪间隙模糊", "邻近系膜脂肪间隙模糊", "外膜",
)
_T2_REPORT_TERMS = ("累及固有肌层", "侵犯固有肌层", "累及肌层", "侵犯肌层")
_T1_REPORT_TERMS = ("黏膜下", "粘膜下", "局限于黏膜", "局限于粘膜")

# Report-text fallback for "lower rectum".
_LOWER_RECTUM_LOCATION_TERMS = ("下段", "低位", "肛管", "中下段", "直肠全段", "全段")
_OTHER_LOCATION_TERMS = ("上段", "中段", "中上段", "乙状结肠交界区")
_LOWER_RECTUM_REPORT_TERMS = ("直肠下段", "低位直肠", "累及肛管", "中下段")
_OTHER_REPORT_TERMS = ("直肠上段", "直肠中段", "中上段", "直肠乙状结肠交界区")
_ANORECTAL_DISTANCE_PATTERN = re.compile(
    r"(?:距肛缘|距肛门|距离肛门|距离肛缘|下缘距肛缘|下缘距肛门|下缘距离肛门|下缘距离肛缘)"
    r"约?\s*([0-9]+(?:\.[0-9]+)?)\s*(cm|厘米|mm|毫米)",
    re.IGNORECASE,
)
_ANORECTAL_DISTANCE_CUT_OFF_CM = 5.0


def _text(value: object) -> str:
    """Blank (None or NaN) becomes an empty string; everything else is stripped text."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _finding_state(value: object, *, blank_as_negative: bool) -> bool | None:
    """Interpret a binary finding; None means neither positive nor negative."""
    s = _text(value)
    if not s:
        return False if blank_as_negative else None
    lowered = s.lower()
    if lowered in _POSITIVE_VALUES:
        return True
    if lowered in _NEGATIVE_VALUES:
        return False
    if any(term in s for term in _NEGATIVE_TERMS):
        return False
    if any(term in s for term in _POSITIVE_TERMS):
        return True
    return None


def _anorectal_distance_cm(report: str) -> float | None:
    match = _ANORECTAL_DISTANCE_PATTERN.search(report)
    if not match:
        return None
    value = float(match.group(1))
    return value / 10.0 if match.group(2).lower() in {"mm", "毫米"} else value


def t_category(depth_value: object, report: str = "") -> str:
    """Return T1-T4 (with a lowercase suffix such as 'T3a' if given), or '' if undetermined."""
    depth_text = _text(depth_value).upper().replace(" ", "")
    if depth_text in _ENCODED_T_CATEGORY:
        return _ENCODED_T_CATEGORY[depth_text]
    if depth_text in _BLANK_TOKENS:
        depth_text = ""
    match = _T_CATEGORY_PATTERN.search(depth_text)
    if match:
        return f"T{match.group(1)}{match.group(2).lower()}"
    if not report:
        return ""
    if any(re.search(pattern, report) for pattern in _T4_REPORT_PATTERNS):
        return "T4"
    if any(term in report for term in _T3_REPORT_TERMS):
        return "T3"
    if any(term in report for term in _T2_REPORT_TERMS):
        return "T2"
    if any(term in report for term in _T1_REPORT_TERMS):
        return "T1"
    return ""


def is_lower_rectum(location_value: object, report: str = "") -> bool | None:
    """True for a lower-rectal tumour, False for another site, None if undetermined."""
    location = _text(location_value)
    if location in _ENCODED_LOWER_RECTUM:
        return _ENCODED_LOWER_RECTUM[location]
    if location.lower() in {"none", "nan", "na", "n/a", "0", "0.0"}:
        location = ""
    if any(term in location for term in _LOWER_RECTUM_LOCATION_TERMS):
        return True
    if location and any(term in location for term in _OTHER_LOCATION_TERMS):
        return False
    if any(term in report for term in _LOWER_RECTUM_REPORT_TERMS):
        return True
    if any(term in report for term in _OTHER_REPORT_TERMS):
        return False
    distance_cm = _anorectal_distance_cm(report)
    if distance_cm is not None:
        return distance_cm <= _ANORECTAL_DISTANCE_CUT_OFF_CM
    return None


def classify_risk(
    location: object,
    invasion_depth: object,
    mesorectal_nodes: object,
    extramesorectal_nodes: object,
    crm: object,
    emvi: object,
    report: object = "",
    *,
    use_report_fallback: bool = True,
) -> str | None:
    """Return 'high', 'intermediate' or 'low'; None when the case is unassessable."""
    report_text = _text(report) if use_report_fallback else ""
    t_stage = t_category(invasion_depth, report_text)

    high_states = (
        _finding_state(crm, blank_as_negative=True),
        _finding_state(emvi, blank_as_negative=True),
        _finding_state(extramesorectal_nodes, blank_as_negative=True),
        None if not t_stage else t_stage in {"T4", "T4b", "T4c", "T4d"},
    )
    if any(state is True for state in high_states):
        return HIGH
    if any(state is None for state in high_states):
        return None

    if t_stage in {"T2", "T3", "T3a", "T3b", "T3c", "T3d"}:
        lower_rectum = is_lower_rectum(location, report_text)
    else:
        lower_rectum = False
    intermediate_states = (
        _finding_state(mesorectal_nodes, blank_as_negative=True),
        None if not t_stage else t_stage in {"T3c", "T3d", "T4a"},
        lower_rectum,
    )
    if any(state is True for state in intermediate_states):
        return INTERMEDIATE
    if any(state is None for state in intermediate_states):
        return None
    return LOW


def classify_case(case: dict, *, use_report_fallback: bool = True) -> str | None:
    """Classify one row of an extraction output (keys are the P1 field names)."""
    return classify_risk(
        case.get(FIELD_LOCATION),
        case.get(FIELD_DEPTH),
        case.get(FIELD_MESORECTAL_NODES),
        case.get(FIELD_EXTRAMESORECTAL_NODES),
        case.get(FIELD_CRM),
        case.get(FIELD_EMVI),
        case.get(FIELD_REPORT, ""),
        use_report_fallback=use_report_fallback,
    )


def _label(risk: str | None) -> str:
    return UNASSESSABLE_ZH if risk is None else LABELS_ZH[risk]


def _validate_header(header: list[str]) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")


def _rows_from_xlsx(path: Path) -> Iterator[dict]:
    from openpyxl import load_workbook  # declared dependency of this project

    sheet = load_workbook(path, read_only=True, data_only=True).active
    rows = sheet.iter_rows(values_only=True)
    header = [str(cell) if cell is not None else "" for cell in next(rows)]
    _validate_header(header)
    for row in rows:
        if row is None or all(cell is None for cell in row):
            continue
        yield dict(zip(header, row))


def _rows_from_csv(path: Path) -> Iterator[dict]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        _validate_header([str(name) for name in reader.fieldnames or []])
        for row in reader:
            if any((value or "").strip() for value in row.values()):
                yield {key: value for key, value in row.items() if key is not None}


def read_cases(path: Path) -> Iterator[dict]:
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        yield from _rows_from_xlsx(path)
    elif path.suffix.lower() == ".csv":
        yield from _rows_from_csv(path)
    else:
        raise ValueError(f"unsupported input format: {path.suffix}")


def write_results(results: Iterable[tuple[object, str]], output: Path) -> None:
    if output.suffix.lower() == ".csv":
        with open(output, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([FIELD_PATIENT_ID, "ESMO"])
            writer.writerows(results)
        return
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.append([FIELD_PATIENT_ID, "ESMO"])
    for row in results:
        sheet.append(list(row))
    workbook.save(output)


def default_output_path(source: Path, output_dir: Path | None = None) -> Path:
    stem = source.stem
    for suffix in ("_FE_encode", "_FE"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return (output_dir or source.parent) / f"{stem}_ESMO{source.suffix.lower()}"


def process(source: Path, output_dir: Path | None, use_report_fallback: bool) -> Path:
    results = [
        (case.get(FIELD_PATIENT_ID), _label(classify_case(case, use_report_fallback=use_report_fallback)))
        for case in read_cases(source)
    ]
    output = default_output_path(source, output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_results(results, output)
    return output


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Assign the ESMO-adapted risk category from extracted findings.")
    result.add_argument("inputs", nargs="*", type=Path, help="Extraction outputs (.xlsx or .csv).")
    result.add_argument("-o", "--output-dir", type=Path, help="Directory for the *_ESMO outputs.")
    result.add_argument(
        "--no-report-fallback",
        action="store_true",
        help="Use the extracted fields only; do not read the Report text for a missing T category or location.",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    for source in args.inputs:
        output = process(source.resolve(), args.output_dir, not args.no_report_fallback)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
