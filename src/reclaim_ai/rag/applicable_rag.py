"""Corrected production workflow using the frozen retrieval architecture."""

from time import perf_counter

from .agentic_rag import AgenticRAG
from .applicability import POLICY_VERSION, add_handoff, decisions, enforce, request_scope


def scope_from_data(data):
    return request_scope(data["question"], data["filters"], data["requested_materials"],
                         component=bool(data["filters"].get("component_category")))


class ApplicableRAG(AgenticRAG):
    def interpret(self, data, records, conflicts, version, *, retrieval_only=False):
        started = perf_counter()
        request = scope_from_data(data)
        applicable = decisions(request, records, conflicts)
        options = [item for item in data["allowed_measurements"]
                   if applicable[item["measurement"]["evidence_id"]]["status"] == "applicable"]
        filtered = {**data, "allowed_measurements": [{**item, "number": number}
                    for number, item in enumerate(options, 1)], "must_abstain": data["must_abstain"] or not options,
                    "applicability_policy": POLICY_VERSION}
        guard = perf_counter() - started
        result, audit, failure = super().interpret(filtered, records, conflicts, version,
                                                     retrieval_only=retrieval_only or not options)
        started = perf_counter()
        result = enforce(result, applicable, conflicts=conflicts)
        self.progress(f"timing applicability {guard + perf_counter()-started:.9f}")
        # Retain the original scope even if the model rewrote the discovery query.
        return result, {**audit, "requested_conclusion": request, "applicability": applicable}, failure

    def run(self, query, inventory, filters=None, component_id=None, *, audit=None, **kwargs):
        captured = []

        def capture(details):
            captured.append(details)
            if audit is not None:
                audit(details)

        package = super().run(query, inventory, filters, component_id, audit=capture, **kwargs)
        request = captured[0]["requested_conclusion"]
        status = captured[0]["applicability"]
        if not package["response"]["claims"] and not request["missing_prerequisites"]:
            request["missing_prerequisites"].append("applicable_source_checked_measurement")
        package["missing_information"] = sorted(set(package["missing_information"] + request["missing_prerequisites"]))
        package["abstention_reasons"] = sorted(set(package["abstention_reasons"] + request["missing_prerequisites"]))
        return add_handoff(package, request, status)
