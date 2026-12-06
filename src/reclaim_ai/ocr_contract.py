"""Versioned JSON contracts shared by the main and OCR Python runtimes."""

import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
JSON_SCHEMA = "https://json-schema.org/draft/2020-12/schema"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=True, allow_nan=False, indent=2)
            stream.write("\n")
        except Exception:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def array(item, size=None):
    return {"type": "array", "items": item, **({"minItems": size, "maxItems": size} if size is not None else {})}


def nullable(item):
    return {"anyOf": [item, {"type": "null"}]}


def schema(title, fields):
    return {"$schema": JSON_SCHEMA, "title": title, **fields}


STRING = {"type": "string"}
NUMBER = {"type": "number"}
PROBABILITY = {"type": "number", "minimum": 0, "maximum": 1}
COUNT = {"type": "integer", "minimum": 0}
SIZE = {"type": "integer", "minimum": 1}
BOOL = {"type": "boolean"}
HASH = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
OBJECT = {"type": "object"}
BOX = array(NUMBER, 4)
POLYGON = array(array(NUMBER, 2), 4)
VERSION_FIELD = {"type": "integer", "const": VERSION}
ERROR = obj(code=STRING, message=STRING)
STATUS = {"enum": ["ok", "no_text", "unreadable", "skipped", "error"]}
REGION = obj(text=STRING, confidence=PROBABILITY, polygon_xy_pixels=POLYGON,
             polygon_crop_xy_pixels=POLYGON)
REGION["properties"]["polygon_source_xy_pixels"] = POLYGON
CANDIDATE = obj(candidate_id=STRING, rotation_ccw={"enum": [0, 90, 180, 270]},
                transformations=array(STRING), geometry=obj(original_size=array(SIZE, 2),
                resized_size=array(SIZE, 2), angle_ccw={"enum": [0, 90, 180, 270]}),
                text=STRING, mean_confidence=nullable(PROBABILITY), minimum_confidence=nullable(PROBABILITY),
                regions=array(REGION), prediction_seconds=NUMBER)
OBSERVATION = obj(mode={"enum": ["rotation", "adaptive"]}, early_exit={"type": "boolean", "const": False},
                  candidates=array(CANDIDATE), selected=nullable(CANDIDATE),
                  alternatives=array(STRING), ambiguous=BOOL, selection_rationale=STRING,
                  deduplicated=array(OBJECT), candidate_count=COUNT, ocr_calls=COUNT,
                  preprocessing_and_selection_seconds=NUMBER, prediction_seconds=NUMBER)
JOB = obj(id=STRING, path=STRING, crop_box=nullable(array(COUNT, 4)),
          crop_size=nullable(array(SIZE, 2)), source_size=nullable(array(SIZE, 2)))
REQUEST = schema("RECLAIM-AI OCR worker request v1", obj(
    schema_version=VERSION_FIELD, request_id=STRING, jobs=array(JOB)))
CACHE_METRICS = obj(hits=COUNT, misses=COUNT, invalidations=COUNT, calls_avoided=COUNT,
                    evictions=COUNT, storage_bytes=COUNT, payload_bytes=COUNT, entries=COUNT,
                    write_failures=COUNT)
ITEM = obj(id=STRING, status=STATUS, error=nullable(ERROR), observation=nullable(OBSERVATION),
           crop_sha256=nullable(HASH), crop_size=nullable(array(SIZE, 2)), seconds=NUMBER,
           cache_hit=BOOL, ocr_calls=COUNT)
RESPONSE = schema("RECLAIM-AI OCR worker response v1", obj(
    schema_version=VERSION_FIELD, request_id=STRING, status={"enum": ["ok", "partial", "error"]},
    results=array(ITEM), error=nullable(ERROR), execution=nullable(OBJECT), cache=nullable(CACHE_METRICS),
    metrics=nullable(obj(initialization_count=COUNT, new_initializations=COUNT, initialization_seconds=NUMBER,
                         processing_seconds=NUMBER, ocr_calls=COUNT, peak_paddle_gpu_bytes=nullable(COUNT)))))


def validate(value, contract, *, root=None, path="$"):
    """Validate the JSON Schema vocabulary used by the local versioned contracts."""
    root = contract if root is None else root
    if "$ref" in contract:
        ref = contract["$ref"]
        if not ref.startswith("#/$defs/"):
            raise ValueError(f"{path}: expected a local schema reference")
        validate(value, root["$defs"][ref.split("/")[-1]], root=root, path=path)
        return
    if "anyOf" in contract:
        for alternative in contract["anyOf"]:
            try:
                validate(value, alternative, root=root, path=path)
                return
            except ValueError:
                continue
        raise ValueError(f"{path}: no permitted schema matched")
    kind = contract.get("type")
    numeric = type(value) in (int, float) and (type(value) is int or math.isfinite(value))
    matches = {None: True, "object": isinstance(value, dict), "array": isinstance(value, (list, tuple)),
               "number": numeric, "integer": type(value) is int, "boolean": type(value) is bool,
               "string": isinstance(value, str), "null": value is None}
    if not matches.get(kind, False):
        raise ValueError(f"{path}: expected {kind}")
    if "const" in contract and value != contract["const"] or "enum" in contract and value not in contract["enum"]:
        raise ValueError(f"{path}: value outside allowed domain")
    if kind == "object":
        props = contract.get("properties", {})
        if any(key not in value for key in contract.get("required", ())):
            raise ValueError(f"{path}: required field missing")
        if contract.get("additionalProperties") is False and value.keys() - props.keys():
            raise ValueError(f"{path}: unexpected fields")
        for key in value.keys() & props.keys():
            validate(value[key], props[key], root=root, path=f"{path}.{key}")
        additional = contract.get("additionalProperties")
        if isinstance(additional, dict):
            for key in value.keys() - props.keys():
                validate(value[key], additional, root=root, path=f"{path}.{key}")
    if kind == "array":
        if not contract.get("minItems", 0) <= len(value) <= contract.get("maxItems", len(value)):
            raise ValueError(f"{path}: invalid array length")
        if "items" in contract:
            for index, item in enumerate(value):
                validate(item, contract["items"], root=root, path=f"{path}[{index}]")
    if kind == "string" and (len(value) < contract.get("minLength", 0)
                             or "pattern" in contract and not re.search(contract["pattern"], value)):
        raise ValueError(f"{path}: invalid string")
    if kind in {"number", "integer"} and not contract.get("minimum", value) <= value <= contract.get("maximum", value):
        raise ValueError(f"{path}: number outside allowed bounds")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def error(code, message):
    return {"code": code, "message": str(message)[:1000]}


def item_failure(job_id, issue, seconds=0):
    return {"id": job_id, "status": "error", "error": issue, "observation": None, "crop_sha256": None,
            "crop_size": None, "seconds": seconds, "cache_hit": False, "ocr_calls": 0}


def worker_failure(request_id, issue):
    return {"schema_version": VERSION, "request_id": request_id, "status": "error", "results": [],
            "error": issue, "execution": None, "cache": None, "metrics": None}
