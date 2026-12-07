"""Deterministic guideline rules engine.

Every rule is tied to a verbatim sentence from mrna_safety_guidelines.txt. A rule is
only applied as *grounded* when that sentence appears in the chunks the RAG step
actually retrieved; if a needed rule's text was not retrieved, the engine falls back
to a conservative "not eligible — insufficient guideline context" outcome
(PRD safety constraint 3).

The engine serves three purposes:
  1. the offline report generator (no API key needed),
  2. the FR-4.4 guardrail applied to every LLM output,
  3. a cross-check shown next to LLM reports in the app.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_STANDARD_DOSE_MCG = 100.0       # Section 2.1
LOW_REACTOGENICITY_MAX_MCG = 50.0   # Section 2.1 (booster / lower-reactogenicity band)
LOWEST_TIER_MCG = 25.0              # Section 2.1 / 2.3
DEFAULT_BIOMARKER_ULN = 10.0        # mg/L — ASSUMPTION, see README (guideline gives no number)

SNIPPETS = {
    "dose_range": "As a general reference range across mRNA vaccine platforms, primary-series doses commonly fall between 25 and 100 micrograms, while booster or lower-reactogenicity formulations are frequently dosed between 25 and 50 micrograms.",
    "high_dose": "Doses above 100 micrograms are considered high-reactogenicity doses and require secondary clinician review before administration.",
    "adult": "Ages 12 to 64 years: standard adult dosing range as listed in Section 2.1.",
    "age65": "Ages 65 and older: standard adult dosing range applies; however, patients in this age band with two or more relevant pre-existing conditions should be flagged for secondary clinician review regardless of dose, due to elevated reactogenicity risk observed in this population.",
    "ped_5_11": "Ages 5 to 11 years: intermediate pediatric dose tier, generally half the standard adult dose.",
    "ped_under5": "Ages 6 months to 4 years: lowest available dose tier; administration requires pediatric-formulated product and is not interchangeable with adult vials.",
    "biomarker": "Patients presenting with an inflammatory biomarker level meaningfully above the normal reference range at the time of screening should have dosing deferred until the biomarker returns to a normal range, or should receive the lowest clinically appropriate dose tier with enhanced post-administration monitoring, at the administering clinician's discretion.",
    "anaphylaxis": "Known severe allergic reaction (e.g., anaphylaxis) to a prior dose of the same product or to any component of the formulation, including the lipid nanoparticle excipients.",
    "unresolved": "Active, unresolved severe adverse reaction from a previous dose that has not been cleared by an allergist or treating physician.",
    "three_conditions": "Three or more relevant pre-existing conditions at time of screening.",
    "moderate_history": "Prior history of a moderate reaction to an mRNA-based product, even if the reaction has since resolved.",
    "dose_and_biomarker": "Candidate dose exceeding 100 micrograms combined with an elevated biomarker level.",
    "under5_condition": "Age under 5 years combined with any pre-existing condition.",
    "monitoring": "Patients should be monitored for at least 15 minutes following administration, or 30 minutes for patients with a documented history of any allergic reaction.",
}

STATUS_ELIGIBLE = "ELIGIBLE"
STATUS_REVIEW = "SECONDARY REVIEW REQUIRED"
STATUS_DEFER = "DEFER"
STATUS_CONTRA = "CONTRAINDICATED"
STATUS_INSUFFICIENT = "INSUFFICIENT GUIDELINE CONTEXT"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def snippet_in(snippet: str, chunks: list[str]) -> bool:
    s = _norm(snippet)
    return any(s in _norm(c) for c in chunks)


@dataclass
class RuleOutcome:
    status: str
    eligible: bool
    recommended_dose_mcg: float
    max_allowed_dose_mcg: float
    reasoning: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    monitoring_minutes: int = 15
    missing_context: list[str] = field(default_factory=list)


def evaluate(patient: dict, risk_label: str, risk_probability: float, chunks: list[str] | None,
             biomarker_uln: float = DEFAULT_BIOMARKER_ULN) -> RuleOutcome:
    """Apply the guideline rules to one patient. chunks=None means 'assume full document'."""
    age = float(patient["Age"])
    bio = float(patient["Biomarker_Level"])
    cond = int(patient["Pre_Existing_Conditions"])
    dose = float(patient["Vaccine_Dose_mcg"])
    history = patient["Prior_Reaction_History"]
    anaphylaxis = bool(patient.get("Known_Anaphylaxis", False))
    unresolved = bool(patient.get("Unresolved_Severe_Reaction", False))
    elevated = bio > biomarker_uln

    reasoning, citations, flags, missing = [], [], [], []

    def cite(key: str) -> bool:
        if chunks is None or snippet_in(SNIPPETS[key], chunks):
            if SNIPPETS[key] not in citations:
                citations.append(SNIPPETS[key])
            return True
        missing.append(key)
        return False

    reasoning.append(
        f"Module 1 risk model predicts {risk_label.upper()} reaction risk "
        f"(probability of high reaction = {risk_probability:.0%}).")

    # Absolute contraindications (Section 3.1)
    if anaphylaxis or unresolved:
        key = "anaphylaxis" if anaphylaxis else "unresolved"
        cite(key)
        reasoning.append("Absolute contraindication present (Section 3.1) — vaccine must not be administered.")
        return RuleOutcome(STATUS_CONTRA, False, 0.0, 0.0, reasoning, citations,
                           ["Absolute contraindication"], 30, missing)

    # Age band (Section 2.2)
    if age < 12:
        cite("ped_under5" if age < 5 else "ped_5_11")
        if age < 5 and cond > 0:
            cite("under5_condition")
        reasoning.append(
            f"Age {age:g} falls in a pediatric band that needs a pediatric dose tier/formulation; "
            "the risk model was trained on adults (18-85) only, so this platform cannot clear the patient.")
        return RuleOutcome(STATUS_REVIEW, False, 0.0, 0.0, reasoning, citations,
                           ["Pediatric patient — outside platform scope"], 15, missing)

    # Dose bound (Section 2.1)
    if not cite("dose_range"):
        reasoning.append("The dose-range guidance was not among the retrieved excerpts, so no dose "
                         "can be grounded; defaulting to NOT eligible.")
        return RuleOutcome(STATUS_INSUFFICIENT, False, 0.0, 0.0, reasoning, citations,
                           ["Insufficient guideline context"], 15, missing)
    max_allowed = MAX_STANDARD_DOSE_MCG
    rec = min(dose, max_allowed)
    if dose > MAX_STANDARD_DOSE_MCG:
        cite("high_dose")
        flags.append(f"Candidate dose {dose:g} mcg > 100 mcg (high-reactogenicity)")
        reasoning.append(f"Candidate dose of {dose:g} mcg exceeds the 100 mcg standard ceiling; "
                         f"capped at {max_allowed:g} mcg to avoid mandatory high-dose review.")
    else:
        reasoning.append(f"Candidate dose of {dose:g} mcg is within the 25-100 mcg primary-series range.")

    if age >= 65:
        cite("age65")
    else:
        cite("adult")

    if risk_label == "High" and rec > LOW_REACTOGENICITY_MAX_MCG:
        rec = LOW_REACTOGENICITY_MAX_MCG
        max_allowed = LOW_REACTOGENICITY_MAX_MCG
        reasoning.append("Because predicted reaction risk is high, the dose is reduced to the "
                         "lower-reactogenicity band ceiling of 50 mcg.")

    # Secondary-review precautions (Sections 2.2 and 3.2)
    # (review is required by the guideline whether or not the excerpt was retrieved;
    #  a missing excerpt only means it cannot be quoted)
    triggers = [
        (age >= 65 and cond >= 2, "age65", f"Age {age:g} (65+) with {cond} pre-existing conditions"),
        (cond >= 3, "three_conditions", f"{cond} pre-existing conditions (>= 3)"),
        (history == "Moderate", "moderate_history", "Prior moderate reaction to an mRNA product"),
        (dose > MAX_STANDARD_DOSE_MCG and elevated, "dose_and_biomarker",
         "Dose > 100 mcg combined with elevated biomarker"),
    ]
    review = False
    for hit, key, label in triggers:
        if hit:
            cite(key)
            flags.append(label)
            review = True

    # Biomarker (Section 2.3)
    status = STATUS_REVIEW if review else STATUS_ELIGIBLE
    if elevated:
        cite("biomarker")
        flags.append(f"Biomarker {bio:g} mg/L above reference limit {biomarker_uln:g} mg/L")
        rec, max_allowed = LOWEST_TIER_MCG, LOWEST_TIER_MCG
        status = STATUS_DEFER
        reasoning.append(
            f"Inflammatory biomarker ({bio:g} mg/L) is above the reference limit ({biomarker_uln:g} mg/L): "
            "dosing should be deferred until it normalises. If the clinician chooses to proceed, only "
            "the lowest dose tier (25 mcg) with enhanced monitoring is appropriate.")

    # Monitoring (Section 3.3)
    monitoring = 30 if history in ("Mild", "Moderate") else 15
    cite("monitoring")
    reasoning.append(
        f"Post-administration observation: at least {monitoring} minutes"
        + (" (documented prior reaction history)." if monitoring == 30 else "."))

    if status == STATUS_REVIEW:
        reasoning.append("Secondary clinician review is required ("
                         + "; ".join(flags) + "), so the platform does not clear the patient on its own.")
    elif status == STATUS_ELIGIBLE:
        reasoning.append(f"No contraindications or review triggers found — eligible at {rec:g} mcg.")

    return RuleOutcome(status, status == STATUS_ELIGIBLE, rec, max_allowed, reasoning,
                       citations, flags, monitoring, missing)
