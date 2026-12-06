"""Persistent Qdrant local-mode development adapter with separate retrieval lanes."""

import os
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

FILTER_FIELDS = {
    "source_id", "document_id", "material", "waste_category", "component_category", "evidence_category",
    "verification_status", "publication_year", "evidence_ids", "source_access_status", "source_page",
}


def point_id(chunk_id):
    return str(uuid5(NAMESPACE_URL, "reclaim-scientific-v1:" + chunk_id))


def query_settings(settings):
    return {**settings, "deployment": os.environ.get("RECLAIM_QDRANT_BACKEND", settings["deployment"]),
            "collection": os.environ.get("RECLAIM_QDRANT_COLLECTION", settings["collection"])}


class VectorStore:
    def __init__(self, path, settings, dimension, *, create=True):
        from qdrant_client import QdrantClient, models
        self.models = models
        mode = settings.get("deployment", "local")
        if mode == "local":
            if not create and not path.is_dir():
                raise ValueError("Qdrant local directory is missing")
            self.client = QdrantClient(path=str(path))
        elif mode == "server":
            url = os.environ.get("RECLAIM_QDRANT_URL", "")
            address = urlsplit(url)
            if address.scheme not in {"http", "https"} or not address.hostname or address.username:
                raise ValueError("Set RECLAIM_QDRANT_URL to an HTTP(S) server URL without credentials")
            self.client = QdrantClient(url=url, timeout=10)
        else:
            raise ValueError("RECLAIM_QDRANT_BACKEND must be local or server")
        self.settings = settings
        self.name = settings["collection"]
        self.dense, self.sparse = settings["dense_name"], settings["sparse_name"]
        try:
            if not self.client.collection_exists(self.name):
                if not create:
                    raise ValueError(f"Qdrant collection {self.name} is missing")
                self.client.create_collection(self.name, vectors_config={
                    self.dense: models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
                    sparse_vectors_config={self.sparse: models.SparseVectorParams()})
            params = self.client.get_collection(self.name).config.params
            if (not isinstance(params.vectors, dict) or set(params.vectors) != {self.dense}
                    or params.vectors[self.dense].size != dimension
                    or params.vectors[self.dense].distance != models.Distance.COSINE
                    or set(params.sparse_vectors or {}) != {self.sparse}
                    or params.sparse_vectors[self.sparse].modifier not in (None, models.Modifier.NONE)):
                raise ValueError("Incompatible Qdrant collection schema")
        except Exception:
            self.client.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.client.close()

    def put(self, rows):
        points = [self.models.PointStruct(id=point_id(payload["chunk_id"]),
                  vector={self.dense: vector["dense"], self.sparse: self.models.SparseVector(**vector["sparse"])},
                  payload=payload) for payload, vector in rows]
        self.client.upsert(self.name, points, wait=True)

    def delete(self, points):
        if points:
            self.client.delete(self.name, self.models.PointIdsList(points=points), wait=True)

    def points(self, *, with_vectors=False, limit=128):
        offset = None
        while True:
            rows, offset = self.client.scroll(self.name, offset=offset, limit=limit, with_vectors=with_vectors, with_payload=True)
            yield from rows
            if offset is None:
                break

    def search(self, lane, vector, filters=None, limit=5, *, evidence_any=None):
        if lane not in {"dense", "sparse"} or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid retrieval lane or limit")
        filters = filters or {}
        if filters.keys() - FILTER_FIELDS:
            raise ValueError("Invalid metadata filter")
        if lane == "sparse" and not vector["sparse"]["indices"]:
            return []
        using = self.dense if lane == "dense" else self.sparse
        query = vector["dense"] if lane == "dense" else self.models.SparseVector(**vector["sparse"])
        conditions = [self.models.FieldCondition(key=k, match=self.models.MatchValue(value=v))
                      for k, v in filters.items()]
        if evidence_any is not None:
            if not evidence_any:
                return []
            conditions.append(self.models.FieldCondition(key="evidence_ids",
                              match=self.models.MatchAny(any=evidence_any)))
        metadata = self.models.Filter(must=conditions) if conditions else None
        response = self.client.query_points(self.name, query=query, using=using, query_filter=metadata, limit=limit)
        return [{"point_id": str(hit.id), "score": hit.score, "payload": hit.payload} for hit in response.points]
