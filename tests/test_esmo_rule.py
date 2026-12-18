import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "esmo_rule.py"
_spec = importlib.util.spec_from_file_location("esmo_rule", SCRIPT)
esmo_rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(esmo_rule)

HIGH = esmo_rule.HIGH
INTERMEDIATE = esmo_rule.INTERMEDIATE
LOW = esmo_rule.LOW
NEGATIVE_FINDINGS = {
    "mesorectal_nodes": "无",
    "extramesorectal_nodes": "无",
    "crm": "无",
    "emvi": "无",
}


def risk(location, invasion_depth, **changes):
    case = {"location": location, "invasion_depth": invasion_depth, **NEGATIVE_FINDINGS}
    case.update(changes)
    return esmo_rule.classify_risk(**case)


def test_high_risk_takes_precedence_over_intermediate_risk():
    # A lower-rectal T3 tumour with positive EMVI meets both definitions as written in P2/P3.
    assert risk("下段", "T3", emvi="有") == HIGH


def test_each_high_risk_criterion_on_its_own():
    assert risk("上段", "T4") == HIGH
    assert risk("上段", "T2", crm="有") == HIGH
    assert risk("上段", "T2", emvi="有") == HIGH
    assert risk("上段", "T2", extramesorectal_nodes="有") == HIGH


def test_intermediate_risk():
    assert risk("下段", "T3") == INTERMEDIATE
    assert risk("中下段", "T2") == INTERMEDIATE
    assert risk("上段", "T3", mesorectal_nodes="有") == INTERMEDIATE
    # "whole rectum" counts as a lower-rectal site, as in the implementation as evaluated
    assert risk("直肠全段", "T2") == INTERMEDIATE


def test_low_risk():
    assert risk("下段", "T1") == LOW  # T1 at any site
    assert risk("中段", "T2") == LOW
    assert risk("直肠乙状结肠交界区", "T3") == LOW


def test_blank_or_none_binary_finding_is_scored_as_negative():
    case = {"location": "中段", "invasion_depth": "T3", "mesorectal_nodes": "None",
            "extramesorectal_nodes": None, "crm": "", "emvi": float("nan")}
    assert esmo_rule.classify_risk(**case) == LOW


def test_unassessable_when_the_t_category_is_missing():
    assert risk("中段", "None") is None
    assert risk("中段", "") is None


def test_report_text_supplies_a_missing_t_category():
    assert risk("中段", "None", report="肿瘤突破肌层，侵犯直肠周围脂肪") == LOW
    assert risk("下段", "None", report="肿瘤突破肌层") == INTERMEDIATE
    assert risk("中段", "None", report="病灶侵犯腹膜返折") == HIGH
    assert risk("中段", "None", report="肿瘤突破肌层", use_report_fallback=False) is None


def test_report_text_supplies_a_missing_location():
    assert risk("None", "T3", report="距肛缘约4cm处见肿块") == INTERMEDIATE
    assert risk("None", "T3", report="距肛缘约8cm处见肿块") == LOW
    assert risk("None", "T3", report="直肠上段管壁增厚", use_report_fallback=False) is None


def test_report_text_is_not_used_for_binary_findings():
    assert risk("中段", "T3", crm="None", report="肿瘤距MRF约1mm") == LOW


def test_indeterminate_binary_value_is_not_treated_as_negative():
    assert risk("中段", "T3", crm="不明确") is None


def test_encoded_values_from_the_pipeline_are_accepted():
    negative = {"mesorectal_nodes": 0, "extramesorectal_nodes": 0, "crm": 0, "emvi": 0}
    assert esmo_rule.classify_risk(2, "3", **negative) == LOW  # 2 = mid rectum
    assert esmo_rule.classify_risk(3, 3.0, **negative) == INTERMEDIATE  # 3 = lower rectum
    assert esmo_rule.classify_risk("3", "t4a", **negative) == INTERMEDIATE  # suffixed T4a, not reached by the reported outputs


def test_labels_match_the_archived_prediction_files():
    assert esmo_rule.LABELS_ZH == {HIGH: "高危", INTERMEDIATE: "中危", LOW: "低危"}
    assert esmo_rule.UNASSESSABLE_ZH == "None"
