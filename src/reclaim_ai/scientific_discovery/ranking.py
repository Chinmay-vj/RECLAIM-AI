import re

PATTERNS = {
    "pcb": r"printed circuit boards?|\bwpcbs?\b|\bpcbs?\b",
    "component": r"electronic components?|capacitors?|resistors?|integrated circuits?|inductors?|diodes?|\bleds?\b|transistors?|oscillators?|connectors?|switches",
    "target_metal": r"\b(?:copper|gold|silver|cu|au|ag)\b",
    "quantitative": r"mass fraction|wt\s*%|\bppm\b|m?g/kg|mg/component|icp[ -]?(?:oes|ms)|\bxrf\b|\baas\b|chemical characteri[sz]ation|measured composition",
    "mass": r"component mass|mass per component|mg/component",
    "equipment": r"manufacturer|material declaration|equipment type|motherboards?|mobile phones?",
    "irrelevant": r"circuit design|defect detection|manufacturing inspection|component recognition",
}


def rank(publication, weights):
    context = f"{publication.title} {publication.abstract or ''}"
    signals = {name: weights[name] for name, pattern in PATTERNS.items()
               if re.search(pattern, context, re.I)}
    if any(c.kind == "supplement" for c in publication.candidates) or re.search(r"supplementary data", context, re.I):
        signals["supplement"] = weights["supplement"]
    if "retract" in (publication.status or "").lower():
        signals["retracted"] = weights["retracted"]
    publication.ranking_signals = signals
    publication.relevance_score = sum(signals.values())
    if "component" in signals:
        publication.category = "component_composition"
    elif "pcb" in signals:
        publication.category = "pcb_composition"
    elif re.search(r"recycl|recover", context, re.I):
        publication.category = "recycling_research"

