"""Bounded evidence retrieval, local interpretation and deterministic verification."""

from time import perf_counter

from jsonschema import Draft202012Validator
from huggingface_hub.errors import LocalEntryNotFoundError

from .common import canonical
from .evidence_package import attach_citations, find_conflicts, package
from .evidence_verification import CLAIM_FIELDS, NUMERICAL_CLAIM_FIELDS, SOURCE_CHECKED, claim_template, verify_response
from .hybrid_retrieval import evidence_version, structured_records
from .ollama_backend import OllamaError, PROMPT_VERSION
from .query_planner import PLAN_SCHEMA, plan
from .scientific_reranker import rerank

RESPONSE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["claims", "conflicts", "missing_evidence"],
    "properties": {
        "claims": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "required": list(CLAIM_FIELDS), "additionalProperties": False,
            "properties": {
                field: {"type": ["number", "string", "null"] if field in NUMERICAL_CLAIM_FIELDS else
                         ["integer", "null"] if field == "source_page" else ["string", "null"]}
                for field in CLAIM_FIELDS
            },
        }},
        "conflicts": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 100}},
        "missing_evidence": {"type": "boolean"},
    },
}
EMPTY_RESPONSE = {"claims": [], "conflicts": [], "missing_evidence": True}
SELECTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["measurements", "conflicts", "missing_evidence"],
    "properties": {
        "measurements": {"type": "array", "maxItems": 3, "items": {"type": "integer", "minimum": 1}},
        "conflicts": {"type": "array", "maxItems": 3, "items": {"type": "integer", "minimum": 1}},
        "missing_evidence": {"type": "boolean"},
    },
}


def expand_selection(selection, data):
    measurements = {item["number"]: item["measurement"] for item in data["allowed_measurements"]}
    conflicts = {item["number"]: item["conflict_id"] for item in data["reported_conflicts"]}
    # An out-of-range selection yields an invalid reference for the deterministic verifier.
    return {"claims": [measurements.get(number, {}) for number in selection["measurements"]],
            "conflicts": [conflicts.get(number, "") for number in selection["conflicts"]],
            "missing_evidence": selection["missing_evidence"]}


def selection_schema(data):
    properties = dict(SELECTION_SCHEMA["properties"])
    for output, inputs in (("measurements", "allowed_measurements"), ("conflicts", "reported_conflicts")):
        options = [entry["number"] for entry in data[inputs]]
        properties[output] = ({**properties[output], "items": {"enum": options}} if options else
                              {"type": "array", "maxItems": 0})
    return {**SELECTION_SCHEMA, "properties": properties}


class AgenticRAG:
    selection_cache_stage = "ollama"

    def __init__(self, hybrid, ollama, settings, cache, progress):
        self.hybrid, self.ollama, self.settings = hybrid, ollama, settings
        self.cache, self.progress = cache, progress

    def generate(self, task, data, schema, version, *, cache_response=True):
        if self.ollama is None:
            raise OllamaError("Local interpretation unavailable")
        identity = [PROMPT_VERSION, self.ollama.settings, self.ollama.digest, task, data, schema, version]
        result = self.cache.get("ollama", identity)
        if result is None:
            result = self.ollama.generate(task, data, schema)
            if cache_response:
                self.cache.put("ollama", identity, result)
        Draft202012Validator(schema).validate(result)
        return result, identity

    def interpret(self, data, records, conflicts, version, *, retrieval_only=False):
        blocked = data["must_abstain"]
        presented = {item["measurement"]["evidence_id"] for item in data["allowed_measurements"]}
        response, identity, selection, failure = EMPTY_RESPONSE, None, None, None
        if self.ollama is not None and not retrieval_only:
            try:
                started = perf_counter()
                selection, identity = self.generate(
                    "Select up to three relevant allowed_measurements by their number field. Return [] for "
                    "measurements when must_abstain is true or nothing applies. Select reported conflicts by number. "
                    "Set missing_evidence if the requested evidence is absent.",
                    data, selection_schema(data), version, cache_response=False,
                )
                response = expand_selection(selection, data)
                self.progress(f"timing generation {perf_counter() - started:.6f}")
            except OllamaError as exc:
                failure = str(exc)
        started = perf_counter()
        result = verify_response(response, records, conflicts, blocked, presented)
        self.progress(f"timing verification {perf_counter() - started:.6f}")
        if result["status"] == "supported" and any(not any(
            claim["material"] == material for claim in result["claims"]) for material in data["requested_materials"]):
            result["status"] = "partially_supported"
        if identity is not None and not result["invalid_claim_reasons"]:
            self.cache.put(self.selection_cache_stage, identity, selection)
        audit = {"raw": response, "selection": selection, "presented_ids": sorted(presented), "context": data,
                 "blocked": blocked, "generation_required": not retrieval_only}
        return result, audit, failure

    def run(self, query, inventory, filters=None, component_id=None, *, mode="E5",
            retrieval_only=False, audit=None, frozen_version=None, ranking_depth=None, prepared_scope=None):
        if mode not in {"E1", "E2", "E3", "E4", "E5"}:
            raise ValueError("Unknown RAG configuration")
        started = perf_counter()
        scope = plan(query, inventory, filters, component_id) if prepared_scope is None else prepared_scope
        version = frozen_version or evidence_version(self.hybrid.lookup)
        failures, retrieval, records = [], [], {}
        missing = list(scope["missing_information"])
        round_limit = self.settings["max_rounds"] if mode == "E5" else 1
        final_limit = self.settings["final_results"]
        depth = ranking_depth or final_limit
        self.progress(f"Evidence store version {version}")
        if self.ollama is not None:
            # Check before any PyTorch stage, including when an Ollama response was cached.
            self.ollama.unload()
        search_query = query
        if self.ollama is None and (mode == "E5" or not retrieval_only):
            failures.append("ollama_unavailable")
        elif mode == "E5":
            try:
                plan_started = perf_counter()
                proposal, _ = self.generate(
                    "Plan one focused scientific search query for the specified scope. Keep its meaning.",
                    {"question": query, "filters": scope["filters"], "materials": scope["requested_materials"],
                     "unverified_markings": scope["candidate_markings"][:8], "missing_input": missing},
                    PLAN_SCHEMA, version,
                )
                search_query = proposal["query"].strip() or query
                self.progress(f"timing planning {perf_counter() - plan_started:.6f}")
            except OllamaError as exc:
                failures.append(str(exc))
        materials = scope["requested_materials"] or [None]
        for material in materials:
            exact = dict(scope["filters"])
            if material:
                exact["material"] = material
            rows = attach_citations(self.hybrid.lookup, structured_records(self.hybrid.lookup, exact), exact)
            records.update((row["evidence_id"], row) for row in rows)
            self.progress(f"Structured evidence {material or 'all'} count {len(rows)}")
        for index in range(round_limit):
            ranked_round = []
            self.progress(f"Retrieval round {index + 1}/{round_limit}")
            for material in materials:
                exact = dict(scope["filters"])
                if material:
                    exact["material"] = material
                lanes = {"E1": ("dense",), "E2": ("sparse",)}.get(mode, ("dense", "sparse"))
                search_started = perf_counter()
                candidates = self.hybrid.search(search_query, exact, list(records.values()) if not material else
                                                [row for row in records.values() if row["material"] == material],
                                                version, lanes=lanes)
                if prepared_scope is not None:
                    self.progress(f"timing retrieval {perf_counter()-search_started:.9f}")
                metrics = None
                try:
                    if mode in {"E4", "E5"}:
                        rank_started = perf_counter()
                        ranked, metrics = rerank(search_query, candidates["candidates"], self.settings["reranker"],
                                                 depth, version, self.cache, self.progress)
                        self.progress(f"timing reranking {perf_counter() - rank_started:.6f}")
                        rank_method = "bge_cross_encoder"
                    else:
                        ranked = candidates["candidates"][:depth]
                        rank_method = {"E1": "dense", "E2": "sparse", "E3": "rrf"}[mode]
                except (LocalEntryNotFoundError, OSError) as exc:
                    failure = f"reranker_unavailable:{type(exc).__name__}"
                    if failure not in failures:
                        failures.append(failure)
                    ranked = candidates["candidates"][:self.settings["final_results"]]
                    rank_method = "rrf_degraded"
                ranked_round.extend(ranked[:final_limit])
                retrieval.append({"round": index + 1, "query": search_query, "filters": exact,
                                  "lane_counts": candidates["lane_counts"], "fused_count": len(candidates["candidates"]),
                                  "ranking_method": rank_method, "reranker_metrics": metrics,
                                  "results": [{field: value for field, value in hit.items() if field != "text"}
                                              for hit in ranked]})
            if ranked_round or index == round_limit - 1 or self.ollama is None:
                break
            try:
                plan_started = perf_counter()
                proposal, _ = self.generate(
                    "Rephrase the scientific discovery query using new terminology. Preserve the scope.",
                    {"question": query, "previous_query": search_query, "filters": scope["filters"],
                     "materials": scope["requested_materials"]}, PLAN_SCHEMA, version,
                )
                self.progress(f"timing planning {perf_counter() - plan_started:.6f}")
            except OllamaError as exc:
                failures.append(str(exc))
                break
            revised = proposal["query"].strip()
            if not revised or revised.casefold() in {row["query"].casefold() for row in retrieval}:
                break
            search_query = revised
        records = list(records.values())
        conflicts = find_conflicts(self.hybrid.lookup, records)
        blocked = bool(set(missing) & {"measurement_scope", "requested_material", "verified_component_identity"})
        checked = [row for row in records if row["verification_status"] in SOURCE_CHECKED]
        for material in materials:
            if not any((material is None or row["material"] == material) and row["measured_value"] is not None
                       for row in checked):
                missing.append(f"source_checked_quantitative_evidence:{material or 'requested_scope'}")
        ranks = {identity: rank for rank, identity in reversed(list(enumerate(
            identity for hit in ranked_round for identity in hit["payload"]["evidence_ids"])))}
        checked.sort(key=lambda row: (ranks.get(row["evidence_id"], len(ranks)), row["evidence_id"]))
        data = {"question": query, "filters": scope["filters"], "requested_materials": scope["requested_materials"],
                "must_abstain": blocked, "reported_conflicts": [
                    {**pair, "number": number} for number, pair in enumerate(conflicts[:3], 1)
                ], "allowed_measurements": [], "untrusted_document_excerpts": []}
        budget = self.settings["ollama"]["context_bytes"]
        for row in checked if not blocked else []:
            claims = data["allowed_measurements"]
            claims.append({"number": len(claims) + 1, "measurement": claim_template(row)})
            if len(canonical(data)) > budget * 0.78:
                claims.pop()
                break
        for hit in ranked_round[:self.settings["final_results"]]:
            data["untrusted_document_excerpts"].append(hit["text"][:400])
            if len(canonical(data)) > budget:
                data["untrusted_document_excerpts"].pop()
                break
        if prepared_scope is not None:
            data["scientific_request"] = prepared_scope["scientific_request"]
            data["ranked_evidence_ids"] = [row["evidence_id"] for row in checked]
        result, details, failure = self.interpret(data, records, conflicts, version, retrieval_only=retrieval_only)
        if audit is not None:
            audit(details)
        if failure:
            failures.append(failure)
        if frozen_version is None and version != evidence_version(self.hybrid.lookup):
            raise RuntimeError("Evidence changed during retrieval. Retry against the new store version.")
        self.progress(f"Verification {result['status']}, {len(result['claims'])} claims in {perf_counter()-started:.2f}s")
        return package(inventory, scope, result, retrieval, records, conflicts, missing, version, failures)
