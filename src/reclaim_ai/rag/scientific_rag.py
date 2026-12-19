"""Candidate scientific RAG workflow on the shared retrieval and verifier."""

import re
from time import perf_counter

from jsonschema import Draft202012Validator, ValidationError

from .agentic_rag import AgenticRAG, selection_schema
from .applicability import enforce
from .common import key
from .evidence_verification import claim_template
from .hybrid_retrieval import evidence_version
from .ollama_backend import ContextBudgetError, OllamaError, context_accounting
from .query_planner import COMPONENT_PATTERNS, plan
from .scientific_request import (GUARD, POLICY, PROPOSAL_SCHEMA, REQUEST_SCHEMA, clauses, interpret_clause,
                                 relevant_clause, scientific_decisions, validate_proposal)
from .structured_evidence import handoff

SELECT_TASK = (
    "Select up to three relevant allowed_measurements by their number field. Return [] for "
    "measurements when must_abstain is true or nothing applies. Select reported conflicts by number. "
    "Set missing_evidence if the requested evidence is absent."
)
INTENT_TASK = ("Propose study_specific only with a verbatim source-study anchor in the question. "
               "Otherwise return unresolved and an empty anchor. Never propose sample facts.")


def prepare_requests(query, inventory, filters=None, component_id=None):
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("Query must contain 1 to 500 characters")
    offset = 0
    for clause in clauses(query):
        start = query.index(clause, offset)
        offset = start + len(clause)
        focus = relevant_clause(clause)
        explicit = dict(filters or {})
        # A whole-board question can mention a named individual part as excluded background.
        preliminary = interpret_clause(query, clause, explicit, [], offset=start, component=bool(component_id))
        if (preliminary["aggregation"] in {"complete_pcb", "pooled_pcbs", "pooled_components",
                                           "complete_device", "mixed_e_waste"}
                and preliminary["scope"] == "study_specific" and not component_id):
            for pattern in COMPONENT_PATTERNS.values():
                focus = re.sub(pattern, "part", focus, flags=re.I)
        if "evidence_category" not in explicit and preliminary["quantity_type"] == "absolute_material_mass":
            explicit["evidence_category"] = "material_composition"
        prepared = plan(focus, inventory, explicit, component_id)
        category = prepared["filters"].get("component_category")
        study_category = (category and not component_id and preliminary["scope"]=="study_specific"
                          and not any(e["kind"]=="physical" for e in preliminary["referenced_entities"]))
        request = interpret_clause(query, clause, prepared["filters"], prepared["requested_materials"],
                                   component=bool(category and not study_category), offset=start)
        if study_category and request["aggregation"]=="study_population":
            request.update(aggregation="component_category",target="component")
        anchor = re.search(r"\b(?:journal(?:\s+table)?|table entry|peer-reviewed article)\b",focus,re.I)
        if anchor and request["scope"]=="ambiguous" and not request["referenced_entities"]:
            request = validate_proposal(request, {"scope":"study_specific","anchor":anchor[0]})
            if request["scope"]=="study_specific":
                request["interpretation_provenance"]="deterministic"
        if request["scope"] == "study_specific" and request["measurement_basis"]:
            prepared["filters"]["measurement_basis"] = request["measurement_basis"]
        yield clause, prepared, request


def fit_selection(data, records, decisions, budget):
    """Choose complete, deduplicated evidence records after applicability and final overhead."""
    slim = {field: data[field] for field in ("question", "filters", "requested_materials", "must_abstain")}
    slim.update(applicability_policy=GUARD, allowed_measurements=[], reported_conflicts=[],
                untrusted_document_excerpts=[])
    if not budget(SELECT_TASK, slim, selection_schema(slim))["fits"]:
        raise ContextBudgetError("Scientific request metadata exceeds the available context budget")
    selected = []
    seen = set()
    # Reserve a first record per requested material before filling with additional measurements.
    ranked = data["ranked_evidence_ids"]
    priority = [next((identity for identity in ranked if records[identity]["material"] == material
                      and decisions[identity]["status"] == "applicable"), None)
                for material in data["requested_materials"]]
    for identity in dict.fromkeys([*filter(None, priority), *ranked]):
        if decisions[identity]["status"] != "applicable":
            continue
        row = records[identity]
        measurement = claim_template(row)
        marker = key({name: value for name, value in measurement.items() if name != "evidence_id"})
        if marker in seen:
            continue
        seen.add(marker)
        item = {"number": len(selected) + 1, "measurement": measurement}
        trial = {**slim, "allowed_measurements": [*selected, item]}
        if budget(SELECT_TASK, trial, selection_schema(trial))["fits"]:
            selected.append(item)
    slim["allowed_measurements"] = selected
    for conflict in data["reported_conflicts"]:
        trial = {**slim, "reported_conflicts": [*slim["reported_conflicts"], conflict]}
        if budget(SELECT_TASK, trial, selection_schema(trial))["fits"]:
            slim = trial
    if any(d["status"] == "applicable" for d in decisions.values()) and not selected:
        raise ContextBudgetError("No complete applicable evidence record fits the available context budget")
    return slim


class ScientificRAG(AgenticRAG):
    selection_cache_stage = "scientific_ollama"

    def generate(self, task, data, schema, version, *, cache_response=True):
        identity = ["SCIENTIFIC", "public", "6.5", POLICY, GUARD, self.ollama.settings, self.ollama.digest,
                    self.ollama.template_sha256, task, data, schema, version]
        result = self.cache.get(self.selection_cache_stage, identity)
        if result is None:
            result = self.ollama.generate(task, data, schema, bounded=True)
            if cache_response:
                self.cache.put(self.selection_cache_stage, identity, result)
        try:
            Draft202012Validator(schema).validate(result)
        except ValidationError:
            raise OllamaError("Cached structured output failed schema validation") from None
        return result, identity

    def interpret(self, data, records, conflicts, version, *, retrieval_only=False):
        started = perf_counter()
        request = data["scientific_request"]
        applicable = scientific_decisions(request, records, conflicts)
        self.progress(f"timing applicability {perf_counter()-started:.9f}")
        failure = None
        began = perf_counter()
        blocked = data["must_abstain"] or not any(d["status"] == "applicable" for d in applicable.values())
        prepared = {**data, "allowed_measurements": [], "must_abstain": blocked}
        budget = self.ollama.budget if self.ollama is not None else (
            lambda task, payload, schema: context_accounting(self.settings["ollama"], task, payload, schema))
        if not blocked and not retrieval_only:
            try:
                prepared = fit_selection(prepared, {r["evidence_id"]: r for r in records}, applicable, budget)
                accounting = budget(SELECT_TASK, prepared, selection_schema(prepared))
                self.progress(f"context budget {accounting['input_bytes']}/{accounting['input_budget']} bytes")
            except ContextBudgetError as exc:
                failure = f"context_budget:{exc}"
                self.progress("context overflow")
        self.progress(f"timing context_preparation {perf_counter()-began:.9f}")
        result, audit, backend_failure = super().interpret(
            prepared, records, conflicts, version, retrieval_only=retrieval_only or blocked or failure is not None)
        if backend_failure and ("context budget" in backend_failure or "token headroom" in backend_failure):
            self.progress("context overflow")
        started = perf_counter()
        result = enforce(result, applicable, conflicts=conflicts)
        self.progress(f"timing applicability_post {perf_counter()-started:.9f}")
        return result, {**audit, "request": request, "applicability": applicable}, failure or backend_failure

    def run(self, query, inventory, filters=None, component_id=None, *, mode="E1", retrieval_only=False,
            frozen_version=None, audit=None, **kwargs):
        version = frozen_version or evidence_version(self.hybrid.lookup)
        started = perf_counter()
        requests = list(prepare_requests(query, inventory, filters, component_id))
        self.progress(f"timing deterministic_interpretation {perf_counter()-started:.9f}")
        packages = []
        assisted = False
        for clause, prepared, request in requests:
            self.progress("deterministic interpretation")
            if not assisted and not retrieval_only and self.ollama is not None and request["scope"] == "ambiguous":
                assisted = True
                started = perf_counter()
                self.progress("LLM-assisted interpretation")
                try:
                    proposal, _ = self.generate(INTENT_TASK, {"question": clause}, PROPOSAL_SCHEMA, version)
                    request = validate_proposal(request, proposal)
                except OllamaError as exc:
                    self.progress(f"intent proposal unavailable: {exc}")
                    request["interpretation_provenance"] = "unresolved_proposal"
                self.progress(f"timing LLM_interpretation {perf_counter()-started:.9f}")
            Draft202012Validator(REQUEST_SCHEMA).validate(request)
            captured = []
            result = super().run(clause, inventory, mode=mode, retrieval_only=retrieval_only,
                                 frozen_version=version, audit=captured.append,
                                 prepared_scope={**prepared, "scientific_request": request}, **kwargs)
            if audit:
                audit(captured[0])
            if not result["response"]["claims"] and not request["missing_prerequisites"]:
                request["missing_prerequisites"].append("applicable_source_checked_measurement")
            for field in ("missing_information", "abstention_reasons"):
                result[field] = sorted(set(result[field] + request["missing_prerequisites"]))
            packages.append(handoff(result, request, captured[0]["applicability"]))
        if frozen_version is None and version != evidence_version(self.hybrid.lookup):
            raise RuntimeError("Evidence changed during scientific interpretation")
        return {"schema_version": POLICY, "conclusions": packages,
                "operational_failures": [failure for package in packages for failure in package["operational_failures"]]}
