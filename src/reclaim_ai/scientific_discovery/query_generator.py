import json
import re

from .providers.base import RequestFailure

TOPICS = (
    "waste printed circuit board metal composition copper gold silver ICP-OES",
    "electronic components mounted printed circuit boards material composition mg/kg ICP-MS",
    "waste PCB copper gold silver concentration measured samples wt% XRF",
    "waste PCB copper concentration wt% AAS",
    "waste PCB gold silver concentrations ppm g/kg",
    "PCB composition by electronic equipment type chemical characterization",
    "PCB substrate internal layer copper material composition",
    "component-mounted versus depopulated printed circuit boards composition",
    *[f"electronic {kind} measured material composition component mass mg/component metal content"
      for kind in ("resistors", "capacitors", "electrolytic capacitors", "integrated circuits",
                   "inductors", "diodes", "LEDs", "transistors", "oscillators", "connectors",
                   "switches and buttons")],
    "electronic components manufacturer material declaration copper gold silver mass fraction",
    "waste printed circuit board chemical characterization supplementary data",
)


def validate_queries(content, maximum):
    data = json.loads(content)
    if not isinstance(data, dict) or not isinstance(queries := data.get("queries"), list):
        raise ValueError("Expected queries array")
    if not 1 <= len(queries) <= maximum:
        raise ValueError("Invalid number of queries")
    result = []
    for query in queries:
        if not isinstance(query, str) or not 8 <= len(query.strip()) <= 220 or re.search(r"https?://|[\x00-\x1f]", query):
            raise ValueError("Invalid search query")
        result.append(" ".join(query.split()))
    return list(dict.fromkeys(result))


def generate_queries(client, cache, maximum, skip):
    topics = list(TOPICS)
    fallback = topics[:maximum]
    if skip:
        return fallback, "deterministic"
    prompt = (
        f"Return JSON with a queries array of at most {maximum} short scholarly search phrases. "
        "Cover PCB and component composition, prioritizing measured Cu, Au and Ag, mass fractions, "
        "wt%, ppm, mg/kg, g/kg, mg/component and ICP-OES, ICP-MS, XRF or AAS. "
        "Exclude circuit design, defect detection, manufacturing inspection and recognition. "
        "Exclude recycling without composition measurements. Generate search phrases only. "
        "Do not invent values, papers, authors, DOI identifiers or URLs. "
        f"Research topics: {topics}"
    )
    key = [client.endpoint, client.model, {k: client.options[k] for k in
           ("num_ctx", "num_predict", "temperature", "think")}, prompt]
    if cached := cache.get("ollama_queries", key):
        client.transport.avoided["ollama"] += 2
        client.transport.logger.info("DeepSeek query cache hit")
        return cached, "deepseek_cache"
    client.transport.logger.info("DeepSeek query cache miss")
    if not client.transport.offline:
        try:
            queries = client.generate(prompt, lambda output: validate_queries(output, maximum))
            # Preserve deterministic topical coverage when sufficient slots are available.
            if maximum > len(topics):
                queries = list(dict.fromkeys([*topics, *queries]))[:maximum]
            cache.put("ollama_queries", key, queries)
            return queries, "deepseek"
        except RequestFailure as exc:
            client.transport.logger.warning("DeepSeek fallback: %s", exc)
    return fallback, "deterministic"

