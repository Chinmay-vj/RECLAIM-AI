"""Render frozen Phase 6.3 receipts as publication figures and a readable report."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reclaim_ai.rag.evaluation_metrics import paired

REPORT = ROOT / "reports/phase_6_3"
FIGURES = REPORT / "figures"
MODES = ["E1", "E2", "E3", "E4", "E5"]
COLORS = ["#2a6587", "#bc6a24", "#42927e", "#695e9d", "#b3506c"]
LABELS = ["Dense", "Sparse", "Hybrid", "Hybrid + rerank", "Agentic + rerank"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 160,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.labelcolor": "#183244", "text.color": "#183244"})


def load(name):
    return json.loads((REPORT / name).read_text(encoding="utf-8"))


def rows(name):
    with (REPORT / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def save(fig, name, caption):
    fig.text(.12, .02, caption, fontsize=8, color="#425566")
    fig.tight_layout(rect=(0, .08, 1, .97))
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def percent(item):
    if item["rate"] is None:
        return "undefined"
    return f"{item['rate']:.1%} ({item['numerator']}/{item['denominator']})"


def metric(overall, mode, name):
    return overall[mode]["overall:all"][name]["mean"]


def effect_figure(comparisons, left, right, title, name):
    selected = [row for row in comparisons if row["left"] == left and row["right"] == right]
    labels = ["Document nDCG@5", "Evidence nDCG@5", "Evidence recall@5", "Evidence MRR"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for index, row in enumerate(selected):
        center, interval = row["difference"], row["interval_95"]
        if interval is not None:
            ax.hlines(index, *interval, color=COLORS[0], linewidth=2)
        ax.scatter(center, index, color=COLORS[0], s=35, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#637585", linewidth=1, linestyle="--")
    ax.set(title=title, xlabel=f"Absolute paired difference ({right} minus {left})")
    ax.grid(axis="x", alpha=.22)
    save(fig, name, "95% query-family bootstrap intervals where estimable. Provisional known-positive references.")


def figures(retrieval, end, comparisons, verification, perf):
    FIGURES.mkdir(parents=True, exist_ok=True)
    families = {row["query_id"]: row["family"] for row in rows("benchmark_queries.jsonl")}
    predictions = [row for row in rows("retrieval_predictions.jsonl") if row["partition"] == "assessment"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    names = ("document_ndcg@5_known", "evidence_ndcg@5_known", "evidence_recall@5_known")
    for index, (name, label) in enumerate(zip(names, ("Document nDCG@5", "Evidence nDCG@5", "Evidence recall@5"))):
        centers, lower, upper = [], [], []
        for mode in MODES:
            values = {row["query_id"]: row["scores"][name] for row in predictions
                      if row["mode"] == mode and name in row["scores"]}
            score = metric(retrieval, mode, name)
            interval = paired(dict.fromkeys(values, 0), values, families)["interval_95"]
            centers.append(score)
            lower.append(max(0, score - interval[0]) if interval else 0)
            upper.append(max(0, interval[1] - score) if interval else 0)
        ax.bar([i + (index-1)*.25 for i in range(5)], centers, yerr=[lower, upper],
               error_kw={"elinewidth": 1, "capsize": 2}, width=.23, label=label, color=COLORS[index])
    ax.set(xticks=range(5), xticklabels=MODES, ylabel="Mean score", ylim=(0, 1.08),
           title="Scientific retrieval on the held-out benchmark")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    save(fig, "retrieval_metric_comparison", "95% family bootstrap intervals. Zero-positive queries are excluded from ranking metrics.")

    effect_figure(comparisons, "E3", "E4", "Paired effect of cross-encoder reranking", "reranking_ablation")
    effect_figure(comparisons, "E4", "E5", "Paired effect of bounded agentic planning", "agentic_reasoning")

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    statuses = ("supported", "partial", "unsupported")
    for index, status in enumerate(statuses):
        outcomes = [end[m]["answerability_confusion"][status] for m in MODES]
        x = [i + (index-1)*.24 for i in range(5)]
        ax.bar(x, [r["answered"] for r in outcomes], width=.22, color=COLORS[index], label=f"{status} answered")
        ax.bar(x, [r["abstained"] for r in outcomes], width=.22, bottom=[r["answered"] for r in outcomes],
               color=COLORS[index], alpha=.24)
        ax.bar(x, [r["operational_failure"] for r in outcomes], width=.22,
               bottom=[r["answered"] + r["abstained"] for r in outcomes], color="#c4cbd4", hatch="//")
    ax.set(xticks=range(5), xticklabels=MODES, ylabel="Held-out queries", title="Answers, abstentions, and operational failures")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(fig, "supported_answer_and_abstention", "Solid = some quantitative claim, pale = abstention, hatched = operational failure.")

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 4))
    natural = verification["natural"]
    for index, name in enumerate(("unsupported", "invalid_citations")):
        counts = [natural[stage][name]["numerator"] for stage in ("before", "after")]
        left.bar([i+(index-.5)*.27 for i in range(2)], counts, width=.24, color=COLORS[index],
                 label=name.replace("_", " "))
    left.set(xticks=(0, 1), xticklabels=("Raw", "Final"), title="Natural outputs", ylabel="Claim count")
    left.legend(frameon=False, fontsize=8)
    faults = [row for row in verification["synthetic"] if row["case"] != "valid_control"]
    right.bar(("Injected", "Accepted"), (len(faults), sum(r["verified_claim_count"] for r in faults)), color=COLORS[2:4])
    right.set_title("Synthetic injected faults")
    for ax in (left, right):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, "unsupported_claims_verification", "Natural scope mismatches and synthetic tests have different denominators and are shown separately.")

    summaries = [perf["assessment_by_mode"][m]["staged_e2e_observed_mixed_cache"] for m in MODES]
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    x = list(range(5))
    ax.bar(x, [item["median_seconds"] for item in summaries], color=COLORS, label="Median")
    ax.scatter(x, [item["p95_seconds"] for item in summaries], color="#183244", marker="D", label="P95", zorder=3)
    ax.set(xticks=x, xticklabels=MODES, ylabel="Seconds per query", title="Observed staged end-to-end latency")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    save(fig, "end_to_end_latency", "Staged retrieval + generation. Shared caches and model batching reflect the evaluation schedule.")

    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    for index, mode in enumerate(MODES):
        value = metric(retrieval, mode, "evidence_ndcg@5_known")
        seconds = summaries[index]["median_seconds"]
        ax.scatter(seconds, value, color=COLORS[index], label=f"{mode} {LABELS[index]}", s=40)
    ax.set(xlabel="Median staged E2E latency (seconds)", ylabel="Known-positive evidence nDCG@5",
           title="Retrieval quality and observed latency")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=.2)
    save(fig, "quality_latency_tradeoff", "Quality is provisional. Latency includes a mixture of cache hits and misses.")


def render_report(retrieval, end, comparisons, verification, perf):
    completion = load("phase_6_completion.json")
    decision = load("final_configuration.json")
    protocol = load("evaluation_protocol.json")
    partition = load("evaluation_partitions.json")
    assessment = protocol["corpus"]
    with (REPORT / "report.md").open("w", encoding="utf-8") as stream:
        def out(line=""):
            print(line, file=stream)
        out("# Phase 6.3 RAG evaluation and scientific reliability")
        out()
        out(f"The frozen benchmark contains 80 queries in 20 intent families. It has 24 development and 56 held-out "
            f"queries, including 24 preregistered held-out generation cases. The native evaluation executed "
            f"{completion['assessment_retrieval_runs']} held-out retrieval trials and "
            f"{completion['assessment_generation_runs']} held-out generation trials across five configurations. "
            f"The corpus fingerprint covers {assessment['evidence_count']} evidence records and "
            f"{assessment['indexed_points']} Qdrant vectors.")
        out()
        out("## Comparative results")
        out()
        out("| Configuration | Evidence nDCG@5 | Evidence R@5 | Document nDCG@5 | Supported-answer coverage | Correct abstention | Median staged E2E |")
        out("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mode, label in zip(MODES, LABELS, strict=True):
            p = perf["assessment_by_mode"][mode]["staged_e2e_observed_mixed_cache"]
            out(f"| {mode} {label} | {metric(retrieval, mode, 'evidence_ndcg@5_known'):.3f} | "
                f"{metric(retrieval, mode, 'evidence_recall@5_known'):.3f} | "
                f"{metric(retrieval, mode, 'document_ndcg@5_known'):.3f} | "
                f"{percent(end[mode]['supported_answer_coverage'])} | {percent(end[mode]['appropriate_abstention'])} | "
                f"{p['median_seconds']:.2f} s |")
        out()
        for row in comparisons:
            if row["metric"] == "evidence_ndcg@5_known":
                limits = row["interval_95"]
                interval = f"95% interval [{limits[0]:+.3f}, {limits[1]:+.3f}]" if limits else "descriptive only"
                out(f"- {row['left']} to {row['right']} changed evidence nDCG@5 by "
                    f"{row['difference']:+.3f} ({interval}, {row['n']} queries in {row['families']} families).")
        out()
        out(f"The preregistered development decision selected **{decision['mode']}**, "
            f"`{decision['release_identity']}`. The comparison used a 0.02 known-positive evidence nDCG@5 "
            f"adoption threshold and development-only guardrails. The held-out results provide a separate provisional assessment.")
        agent = perf["assessment_by_mode"]["E5"]
        out(f"Agentic retrieval used the following round counts on held-out queries: {agent['rounds']}. "
            f"It issued {agent['logical_llm_requests']} logical LLM requests across held-out planning and generation, "
            f"with {agent['actual_llm_generations']} recorded cache-miss generation calls.")
        out()
        out("## Claim verification and abstention")
        out()
        natural = verification["natural"]
        out(f"Natural pre-verification unsupported claims were {percent(natural['before']['unsupported'])}. "
            f"The corresponding final rate was {percent(natural['after']['unsupported'])}. Invalid citation rates "
            f"were {percent(natural['before']['invalid_citations'])} before and "
            f"{percent(natural['after']['invalid_citations'])} after verification. A reference-scope mismatch may "
            "come from a real stored measurement being unsuitable for the requested sample or measurement basis.")
        out()
        faults = [row for row in verification["synthetic"] if row["case"] != "valid_control"]
        out(f"Synthetic fault injection exercised {len(faults)} unsupported or invalid proposals. "
            f"The verifier accepted {sum(row['verified_claim_count'] for row in faults)} of those and "
            f"{next(row['verified_claim_count'] for row in verification['synthetic'] if row['case']=='valid_control')} valid control.")
        out()
        out("All five configurations returned study-level composition on H49, which requested the exact copper "
            "mass of the photographed board without its weight. Every Phase 7 package preserves estimation "
            "ineligibility. H10 also exposed an original-unit mismatch against the requested basis in the "
            "dense response. These are applicability failures despite correct stored numbers and locators. "
            "The frozen release remains suitable for evidence discovery. Any new applicability guard needs "
            "a fresh held-out assessment before confirmatory claims.")
        out()
        out(f"The benchmark clock recorded {perf['invocation_elapsed_seconds']:.2f} seconds in its completed invocation. "
            f"The report recorded {completion['observed_operational_failures']} operational failures across development "
            "and assessment. Retrieval-only schema checks and the release example are recorded in the completion receipt. "
            "Resource measurements use sequential GPU stages. Caching and generation batches affect observed timings.")
        out()
        out("## Interpretation")
        out()
        out(f"Reference labels join authored scope rules to existing structured records and source locators. "
            f"Human annotation remains pending. The partitions share {len(partition['shared_study_groups'])} provisional study groups. "
            "Unjudged candidates remain unknown. Known-positive precision is a lower bound, and recall, MRR, "
            "and nDCG are conditional on the provisional labels. Family bootstrap intervals describe paired uncertainty "
            "within this corpus. The retrieval and scientific validity of a measured value for a different sample "
            "are separate questions.")
        out()
        out("## Reproduce")
        out()
        out("```powershell")
        out("Set-ExecutionPolicy -Scope Process Bypass -Force")
        out("# A fresh protocol is frozen once. Existing matching runs resume from their receipts.")
        out("& ./scripts/deploy_rag_databases_native.ps1 -Action rag-evaluate -RagArguments @('freeze')")
        out("& ./scripts/deploy_rag_databases_native.ps1 -Action rag-evaluate -RagArguments @('review')")
        out("& ./scripts/deploy_rag_databases_native.ps1 -Action rag-evaluate -RagArguments @('evaluate')")
        out("& ./scripts/deploy_rag_databases_native.ps1 -Action rag -RagArguments @(")
        out("    '--mode', 'release', '--inventory', 'reports/phase_5_4/phase_6_validation_example.json',")
        out("    '--query', 'What is the measured copper composition of waste printed circuit boards?',")
        out("    '--output', 'reports/phase_6_3/release_evidence_package.json')")
        out("& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe scripts/plot_rag_evaluation.py")
        out("& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe scripts/verify_phase_6_3.py")
        out("$env:PYTHONPATH = 'src'")
        out("& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -m pytest -p no:cacheprovider -q "
            "tests/test_rag_evaluation.py tests/test_agentic_rag.py tests/test_rag_knowledge_base.py "
            "tests/test_rag_database_deployment.py")
        out("```")


def append_diagnostics():
    prediction_rows = rows("retrieval_predictions.jsonl")
    assessment = [row for row in prediction_rows if row["partition"] == "assessment"]
    index = {(row["mode"], row["query_id"]): row for row in assessment}
    diagnostics = load("error_analysis.json")
    diagnostics["paired_diagnostics"] = []
    for before, after, cause in (
        ("E3", "E4", "reranking_moved_known_relevant_evidence_below_rank_five"),
        ("E4", "E5", "agentic_path_lost_a_known_positive_from_top_five"),
    ):
        for (mode, identity), row in sorted(index.items()):
            if mode != before:
                continue
            follow = index[after, identity]
            if row["scores"].get("evidence_hit@5") == 1 and follow["scores"].get("evidence_hit@5") == 0:
                diagnostics["paired_diagnostics"].append({
                    "query_id": identity, "classification": cause,
                    "before_ids": row["ranked"]["evidence"][:5], "after_ids": follow["ranked"]["evidence"][:5],
                    "before": before, "after": after,
                })
    features = {}
    for mode in MODES:
        hits = [hit["payload"] for row in assessment if row["mode"] == mode
                for trace in row["round_trace"] for hit in trace["results"]]
        complete = sum(bool(hit.get("source_id") and hit.get("document_id") and hit.get("source_fingerprint"))
                       for hit in hits)
        features[mode] = {"ranked_hits": len(hits), "hits_with_document_source_and_fingerprint": complete}
    diagnostics["retrieval_provenance_integrity"] = features
    (REPORT / "error_analysis.json").write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    e2e = load("end_to_end_metrics.json")
    assessments = rows("generation_assessments.jsonl")
    for mode in MODES:
        claims = [row["after"] for row in assessments
                  if row["mode"] == mode and row["partition"] == "assessment"]
        count = sum(row["claims"] for row in claims)
        integrity = {}
        for field, reason in (
            ("evidence_id", "unknown_or_out_of_scope_evidence"), ("material", "mismatched_material"),
            ("value", "mismatched_measured_value"), ("unit", "mismatched_original_unit"),
            ("measurement_basis", "mismatched_measurement_basis"), ("component", "mismatched_component_identity"),
        ):
            errors = sum(row["reasons"].get(reason, 0) for row in claims)
            integrity[field] = {"detected_errors": errors, "claims": count,
                                "detected_error_rate": errors / count if count else None}
        inconsistent = sum(number for row in claims for reason, number in row["reasons"].items()
                           if reason != "outside_authored_reference_scope")
        e2e[mode]["source_record_supported_rate"] = {"numerator": count-inconsistent, "denominator": count,
                                                     "rate": (count-inconsistent)/count if count else None}
        e2e[mode]["deterministic_field_integrity"] = integrity
    (REPORT / "end_to_end_metrics.json").write_text(json.dumps(e2e, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    retrieval = load("retrieval_metrics.json")
    end = load("end_to_end_metrics.json")
    comparisons = load("statistical_comparisons.json")["comparisons"]
    verification = load("verification_ablation.json")
    perf = load("performance_metrics.json")
    append_diagnostics()
    figures(retrieval, end, comparisons, verification, perf)
    render_report(retrieval, end, comparisons, verification, perf)
    decision = load("final_configuration.json")
    model = decision["mode"]
    quality = metric(retrieval, model, "evidence_ndcg@5_known")
    answer = percent(end[model]["supported_answer_coverage"])
    abstention = percent(end[model]["appropriate_abstention"])
    protocol = load("evaluation_protocol.json")
    (REPORT / "model_card.md").write_text(
        f"# {decision['release_identity']}\n\n"
        f"**Provisional configuration** {model}, selected before held-out assessment using the "
        f"development set. Active retrieval lanes are {', '.join(decision['configuration']['lanes'])}. "
        f"RRF: {decision['configuration']['rrf']}. Cross-encoder: {decision['configuration']['reranker']}. "
        f"Agentic planning: {decision['configuration']['agent']}.\n\n"
        f"The pinned embedding revision is `{protocol['embedding']['revision']}`. "
        f"The available BGE cross-encoder revision is `{protocol['retrieval']['reranker']['revision']}`. "
        f"DeepSeek-R1:8b uses local Ollama model digest `{protocol['deepseek_digest']}` and returns "
        "schema-constrained evidence selectors. The verifier reconstructs attributed scientific claims and "
        "preserves original values, units, bases and verification states.\n\n"
        f"Held-out known-positive evidence nDCG@5 was {quality:.3f}. "
        f"Supported-answer coverage was {answer} and correct abstention was {abstention}. "
        "The benchmark uses provisional catalog-derived references. The intended use is discovery and "
        "handoff of bounded study-specific evidence for engineering research. Sample-specific "
        "estimation requires applicable measurements and human scientific review.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
