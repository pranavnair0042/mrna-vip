"""Module 4 — structured clinical safety report generation.

FR-4.2  prompt grounded only in the Module 1 risk output + Module 3 retrieved chunks
FR-4.3  every response validated against ClinicalSafetyReport; exactly one retry on failure
FR-4.4  Recommended_Dose_mg above the guideline bound -> Eligible_For_Vaccine = False
FR-4.5  Disclaimer always present
FR-4.6  each validated report saved as .json + .md

Backends
  * "offline"   — deterministic rules engine (no API key; not an LLM)
  * "anthropic" — Claude via the anthropic SDK      (ANTHROPIC_API_KEY)
  * "openai"    — OpenAI chat completions           (OPENAI_API_KEY)
  * a custom llm_fn(system, user) -> str can be injected (used by the tests' mock LLM)
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from pydantic import ValidationError

from config import DISCLAIMER, REPORTS_DIR, ensure_dirs
from guideline_rules import (DEFAULT_BIOMARKER_ULN, STATUS_ELIGIBLE, RuleOutcome, evaluate,
                             snippet_in)
from rag_index import log_latency
from schemas import ClinicalSafetyReport

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini"}

SYSTEM_PROMPT = """You are a clinical safety reporting assistant for a STUDENT ENGINEERING PROJECT.
You produce a structured vaccine safety report for one patient.

Hard rules — follow every one:
1. Never recommend a dose that contradicts the retrieved guideline text. Doses are given to you in
   micrograms (mcg); Recommended_Dose_mg must be in milligrams (1 mg = 1000 mcg, so 50 mcg = 0.05).
2. Never invent a clinical metric, statistic, threshold or guideline that is not present in the
   guideline excerpts or the patient data below. Use ONLY those two sources.
3. If the excerpts do not contain enough information to decide confidently, set
   Eligible_For_Vaccine to false and explain why in Reasoning_Steps rather than guessing.
   If any secondary-clinician-review trigger, deferral condition or contraindication in the
   excerpts applies, set Eligible_For_Vaccine to false (the platform cannot clear such patients).
4. FDA_Safety_Warnings_Cited must contain EXACT sentences copied verbatim from the excerpts.
5. Always include the Disclaimer field stating this is a student engineering project and not real
   clinical guidance.

Respond with ONE JSON object only — no markdown fences, no prose — with exactly these keys:
{
  "Eligible_For_Vaccine": <true|false>,
  "Recommended_Dose_mg": <number, milligrams>,
  "Reasoning_Steps": [<ordered strings>],
  "FDA_Safety_Warnings_Cited": [<verbatim excerpt sentences>],
  "Disclaimer": "<string>"
}"""


class ReportGenerationError(RuntimeError):
    pass


@dataclass
class ReportResult:
    report: ClinicalSafetyReport
    rules: RuleOutcome
    backend: str
    model: str
    attempts: int
    latency_s: float
    system_prompt: str = ""
    user_prompt: str = ""
    raw_responses: list[str] = field(default_factory=list)
    guardrail_notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ prompt (FR-4.2)
def patient_summary(patient: dict, biomarker_uln: float) -> str:
    bio = float(patient["Biomarker_Level"])
    return (
        f"Patient {patient.get('Patient_ID', 'NEW')}: age {patient['Age']:g} years; "
        f"{int(patient['Pre_Existing_Conditions'])} relevant pre-existing condition(s); "
        f"prior reaction history to mRNA product: {patient['Prior_Reaction_History']}; "
        f"candidate dose {float(patient['Vaccine_Dose_mcg']):g} mcg; "
        f"inflammatory biomarker {bio:g} mg/L "
        f"(screening lab flag: {'ABOVE' if bio > biomarker_uln else 'within'} the normal reference "
        f"range, lab reference limit {biomarker_uln:g} mg/L); "
        f"known anaphylaxis to prior dose/component: {'yes' if patient.get('Known_Anaphylaxis') else 'no'}; "
        f"active unresolved severe reaction: {'yes' if patient.get('Unresolved_Severe_Reaction') else 'no'}."
    )


def build_user_prompt(patient: dict, risk_label: str, risk_probability: float,
                      chunks: list[str], biomarker_uln: float) -> str:
    excerpts = "\n\n".join(f"[Excerpt {i}]\n{c}" for i, c in enumerate(chunks, 1))
    return (
        f"PATIENT DATA:\n{patient_summary(patient, biomarker_uln)}\n\n"
        f"MODULE 1 RISK MODEL OUTPUT:\nPredicted reaction risk: {risk_label} "
        f"(probability of high reaction = {risk_probability:.2f})\n\n"
        f"RETRIEVED GUIDELINE EXCERPTS (your only source of clinical rules):\n{excerpts}\n\n"
        "Generate the structured clinical safety report now."
    )


# ---------------------------------------------------------------------- backends
def make_llm_fn(backend: str, model: str | None = None, api_key: str | None = None) -> Callable[[str, str], str]:
    model = model or DEFAULT_MODELS[backend]
    if backend == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

        def call(system: str, user: str) -> str:
            msg = client.messages.create(model=model, max_tokens=2000, temperature=0,
                                         system=system, messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return call
    if backend == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

        def call(system: str, user: str) -> str:
            r = client.chat.completions.create(
                model=model, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content
        return call
    raise ValueError(f"Unknown backend {backend!r}")


def extract_json(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def call_with_validation(llm_fn: Callable[[str, str], str], system: str, user: str):
    """FR-4.3: validate; on failure retry exactly once with the error fed back."""
    raw = []
    prompt = user
    for attempt in (1, 2):
        out = llm_fn(system, prompt)
        raw.append(out)
        try:
            return ClinicalSafetyReport.model_validate_json(extract_json(out)), attempt, raw
        except ValidationError as e:
            err = e
            prompt = (user + "\n\nYour previous answer failed schema validation:\n"
                      f"{e.errors(include_url=False)}\nReturn a corrected JSON object only.")
    raise ReportGenerationError(
        f"LLM output failed schema validation after 1 retry (2 attempts): {err}")


# -------------------------------------------------------------------- guardrails
def apply_guardrails(report: ClinicalSafetyReport, rules: RuleOutcome, chunks: list[str]):
    data = report.model_dump()
    notes = []
    dose_mcg = data["Recommended_Dose_mg"] * 1000

    # FR-4.4 — dose above the guideline bound for this profile
    if dose_mcg > rules.max_allowed_dose_mcg + 1e-6:
        notes.append(f"Recommended dose {dose_mcg:g} mcg exceeds the guideline bound of "
                     f"{rules.max_allowed_dose_mcg:g} mcg for this profile — dose rejected, capped to "
                     f"the bound and Eligible_For_Vaccine set to false.")
        data["Recommended_Dose_mg"] = rules.max_allowed_dose_mcg / 1000
        data["Eligible_For_Vaccine"] = False

    # Conservative override: never clear a patient the guideline rules do not clear
    if data["Eligible_For_Vaccine"] and rules.status != STATUS_ELIGIBLE:
        notes.append(f"Guideline rules engine status is '{rules.status}' — eligibility overridden to false.")
        data["Eligible_For_Vaccine"] = False

    # Citations must be verbatim from the retrieved excerpts
    kept = [c for c in data["FDA_Safety_Warnings_Cited"] if snippet_in(c, chunks)]
    dropped = len(data["FDA_Safety_Warnings_Cited"]) - len(kept)
    if dropped:
        notes.append(f"{dropped} citation(s) not found verbatim in the retrieved excerpts were removed.")
    if not kept:
        kept = list(rules.citations)
        notes.append("No grounded citations remained — substituted the rules engine's verbatim citations.")
    data["FDA_Safety_Warnings_Cited"] = kept

    # FR-4.5 — required notice always present
    if DISCLAIMER not in data.get("Disclaimer", ""):
        data["Disclaimer"] = DISCLAIMER

    if notes:
        data["Reasoning_Steps"] = data["Reasoning_Steps"] + [f"[Guardrail] {n}" for n in notes]
    return ClinicalSafetyReport.model_validate(data), notes


# ------------------------------------------------------------------ main entry
def generate_report(patient: dict, risk_label: str, risk_probability: float, chunks: list[str],
                    backend: str = "offline", model: str | None = None, api_key: str | None = None,
                    llm_fn: Callable[[str, str], str] | None = None,
                    biomarker_uln: float = DEFAULT_BIOMARKER_ULN) -> ReportResult:
    rules = evaluate(patient, risk_label, risk_probability, chunks, biomarker_uln)
    system = SYSTEM_PROMPT
    user = build_user_prompt(patient, risk_label, risk_probability, chunks, biomarker_uln)
    start = time.perf_counter()

    if backend == "offline" and llm_fn is None:
        report = ClinicalSafetyReport(
            Eligible_For_Vaccine=rules.eligible,
            Recommended_Dose_mg=rules.recommended_dose_mcg / 1000,
            Reasoning_Steps=rules.reasoning + (
                [f"Guideline excerpts needed but not retrieved: {', '.join(rules.missing_context)}."]
                if rules.missing_context else []),
            FDA_Safety_Warnings_Cited=rules.citations or ["(no guideline excerpt applicable)"],
            Disclaimer=DISCLAIMER,
        )
        attempts, raw, used_model = 1, [], "rules-engine"
    else:
        fn = llm_fn or make_llm_fn(backend, model, api_key)
        report, attempts, raw = call_with_validation(fn, system, user)
        used_model = model or DEFAULT_MODELS.get(backend, "custom")

    report, notes = apply_guardrails(report, rules, chunks)
    elapsed = time.perf_counter() - start
    log_latency("llm_report", elapsed, str(patient.get("Patient_ID", "NEW")), f"{backend}:{used_model}")
    return ReportResult(report, rules, backend, used_model, attempts, elapsed, system, user, raw, notes)


# ------------------------------------------------------------- persistence (FR-4.6)
def to_markdown(res: ReportResult, patient: dict, risk_label: str, risk_probability: float) -> str:
    r = res.report
    dose_mcg = r.Recommended_Dose_mg * 1000
    lines = [
        f"# Clinical Safety Report — {patient.get('Patient_ID', 'NEW')}",
        "",
        f"> **DISCLAIMER:** {r.Disclaimer}",
        "",
        f"*Generated {datetime.now():%Y-%m-%d %H:%M} · backend: {res.backend} ({res.model}) · "
        f"attempts: {res.attempts} · {res.latency_s:.2f}s*",
        "",
        "## Decision",
        f"- **Eligible for vaccine:** {'YES' if r.Eligible_For_Vaccine else 'NO'}",
        f"- **Guideline status:** {res.rules.status}",
        f"- **Recommended dose:** {r.Recommended_Dose_mg:g} mg ({dose_mcg:g} mcg)",
        f"- **Predicted reaction risk:** {risk_label} ({risk_probability:.0%})",
        f"- **Observation after administration:** at least {res.rules.monitoring_minutes} minutes",
        "",
        "## Patient profile",
        f"- Age: {patient['Age']:g} · Pre-existing conditions: {int(patient['Pre_Existing_Conditions'])}",
        f"- Biomarker level: {float(patient['Biomarker_Level']):g} mg/L · "
        f"Prior reaction history: {patient['Prior_Reaction_History']}",
        f"- Candidate dose: {float(patient['Vaccine_Dose_mcg']):g} mcg",
        "",
        "## Reasoning steps",
        *[f"{i}. {s}" for i, s in enumerate(r.Reasoning_Steps, 1)],
        "",
        "## Guideline excerpts cited",
        *[f"> {c}\n" for c in r.FDA_Safety_Warnings_Cited],
    ]
    if res.rules.flags:
        lines += ["## Review flags", *[f"- {f}" for f in res.rules.flags], ""]
    return "\n".join(lines) + "\n"


def save_report(res: ReportResult, patient: dict, risk_label: str, risk_probability: float):
    ensure_dirs()
    stem = f"{patient.get('Patient_ID', 'NEW')}_{datetime.now():%Y%m%d_%H%M%S}"
    jpath, mpath = REPORTS_DIR / f"{stem}.json", REPORTS_DIR / f"{stem}.md"
    jpath.write_text(res.report.model_dump_json(indent=2))
    mpath.write_text(to_markdown(res, patient, risk_label, risk_probability))
    return jpath, mpath


if __name__ == "__main__":
    import pandas as pd
    from config import CLEAN_DATA_PATH
    from rag_index import retrieve_for_patient
    from risk_model import load_model, predict_patient

    df = pd.read_csv(CLEAN_DATA_PATH, keep_default_na=False, na_values=[""])
    model = load_model()
    backend = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai" if os.getenv("OPENAI_API_KEY") else "offline"
    for pid in ["P0001", "P0006", "P0222"]:
        p = df[df.Patient_ID == pid].iloc[0].to_dict()
        label, prob = predict_patient(model, p)
        hits, _, _ = retrieve_for_patient(p, p["Biomarker_Level"] > DEFAULT_BIOMARKER_ULN)
        res = generate_report(p, label, prob, [h["text"] for h in hits], backend=backend)
        j, m = save_report(res, p, label, prob)
        print(pid, res.rules.status, res.report.Eligible_For_Vaccine, res.report.Recommended_Dose_mg, "->", j.name)
