"""Deterministic scoring for validated Ethical Evaluation Engine findings."""

import re
from fractions import Fraction


SCORING = {
    "version": "2.0",
    "weights": {"soul": 0.20, "materialism": 0.20, "passionit": 0.30, "frameworks": 0.30},
    "minimum_overall_coverage": 0.60,
    "minimum_group_coverage": 0.50,
}

STATUS_VALUES = {
    "positive": {"signal_present": 1, "mixed": 0.5, "conflict": 0, "no_signal": 0},
    "negative": {"no_signal": 1, "mixed": 0.5, "signal_present": 0},
    "alignment": {"alignment": 1, "mixed": 0.5, "conflict": 0},
}

# Require an explicit absence statement about a rubric signal in a validated quote.
# General statements and silence about the signal provide no evidence of absence.
SIGNAL_TERMS = {
    "soul": {
        "positive": "truthfulness|empathy|consciousness|inner harmony|long-term welfare",
        "negative": "extraction|deception|opportunism|manipulation|malice",
    },
    "materialism": {
        "positive": "sustainability|equitable distribution|collective innovation|circularity",
        "negative": "hyper-consumerism|ecological destruction|hoarding|economic reductionism",
    },
}


def criterion_value(group, criterion, finding):
    polarity = criterion if group in SIGNAL_TERMS else "alignment"
    status = finding.status
    if status in {"not_applicable", "insufficient_information"}:
        return None, status
    value = STATUS_VALUES[polarity].get(status)
    if value is None:
        return None, "status_not_supported_for_criterion"
    if status == "no_signal":
        signals = SIGNAL_TERMS[group][criterion]
        absence = rf"(?:there (?:is|was) no |no )(?:{signals})(?: (?:occurred|was found|was observed))?[.!]"
        if not any(re.fullmatch(absence, quote.strip(), re.I) for quote in finding.supporting_quotes):
            return None, "signal_absence_not_evidenced"
    return value, None


def score_assessment(assessment, rubric):
    weights = {group: Fraction(str(weight)) for group, weight in SCORING["weights"].items()}
    if weights.keys() != rubric.keys() or sum(weights.values()) != 1 or min(weights.values()) < 0:
        raise ValueError("Ethical Evaluation Engine weights must cover the rubric and sum to one")
    breakdown = {}
    notes = []
    weighted_coverage = Fraction(0)
    weighted_score = Fraction(0)
    assessed_count = 0
    for group, weight in weights.items():
        findings = assessment.dimensions.get(group, {})
        criteria = {}
        values = []
        for criterion in rubric[group]:
            finding = findings.get(criterion)
            value, reason = (
                criterion_value(group, criterion, finding) if finding else (None, "missing_finding")
            )
            if value is not None and not any(quote.strip() for quote in finding.supporting_quotes):
                value, reason = None, "no_supporting_quote"
            criteria[criterion] = {"normalized_value": value, "exclusion_reason": reason}
            if value is not None:
                values.append(Fraction(value))

        total = len(criteria)
        assessed = len(values)
        coverage = Fraction(assessed, total)
        assessed_count += assessed
        group_score = sum(values) * 100 / total if assessed else None
        weighted_coverage += weight * coverage
        if group_score is not None:
            weighted_score += weight * group_score
        if not assessed or coverage < Fraction(str(SCORING["minimum_group_coverage"])):
            notes.append(f"{group}_below_minimum_coverage")
        breakdown[group] = {
            "weight": float(weight),
            "score": float(group_score) if group_score is not None else None,
            "total_criteria": total,
            "assessed_criteria": assessed,
            "excluded_criteria": total - assessed,
            "coverage_percentage": float(coverage * 100),
            "criteria": criteria,
        }

    if weighted_coverage < Fraction(str(SCORING["minimum_overall_coverage"])):
        notes.append("overall_below_minimum_coverage")
    if assessment.status != "completed":
        status = assessment.status
        if status == "insufficient_information":
            status = "insufficient_evidence_coverage"
    else:
        status = "insufficient_evidence_coverage" if notes else "calculated"
    partial_score = None
    if status == "insufficient_evidence_coverage" and assessed_count:
        partial_score = {
            "value": float(round(weighted_score, 2)),
            "evidence_coverage": float(round(100 * weighted_coverage, 2)),
            "assessed_criteria": assessed_count,
        }
    return {
        "partial_score": partial_score,
        "ethical_score": float(round(weighted_score, 2)) if status == "calculated" else None,
        "score_status": status,
        "score_version": SCORING["version"],
        "score_breakdown": breakdown,
        "evidence_coverage": float(weighted_coverage * 100),
        "scoring_notes": notes,
        "scoring_thresholds": {
            "minimum_overall_coverage": SCORING["minimum_overall_coverage"],
            "minimum_group_coverage": SCORING["minimum_group_coverage"],
        },
    }
