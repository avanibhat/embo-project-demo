#!/usr/bin/env python3
"""
ingest.py  —  MVP loader for embedding → PostGIS + pgvector

Usage examples
# reference set + build UMAP + affine from it
python ingest.py \
    --emb-file data/pubs_emb.npy \
    --meta-file data/pubs_meta.json \
    --reference \
    --fit

# overlay set (re-use existing UMAP + affine)
python ingest.py \
    --emb-file data/authors_emb.npy \
    --meta-file data/authors_meta.json
"""

import argparse, json, os
from .dimred import Project
import joblib
import numpy as np
import psycopg2, psycopg2.extras as pge
import tqdm

# ---------------------------------------------------------------------------
# Configuration

PG_DSN              = os.getenv("PG_DSN", "host=localhost port=5432 dbname=embeddings user=postgres password=postgres")
UMAP_MODEL_PATH     = "data/viz/umap_model.pkl"
AFFINE_PATH         = "data/viz/affine.npy"
WEBMERC_HALF_EXTENT = 20_000_000.0           # ±20 M ⇒ 40 M span
BATCH_SIZE          = 10_000

# ---------------------------------------------------------------------------
# UMAP helpers

def fit_umap(vecs: np.ndarray):
    projector = Project()
    projector.fit(vecs)
    return projector.umap

def umap_transform(model, vecs: np.ndarray) -> np.ndarray:
    projector = Project(umap=model)
    _, spherical = projector.run(vecs)
    x, y, z = spherical[:, 0], spherical[:, 1], spherical[:, 2]
    x = np.arctan2(x, y)
    y = -np.arccos(z)
    return np.column_stack([x, y])   # shape (N, 2)

# ---------------------------------------------------------------------------
# Affine helpers  (binary .npy on disk)

def compute_affine(xy: np.ndarray) -> np.ndarray:
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    sx = (2 * WEBMERC_HALF_EXTENT) / (xmax - xmin)
    sy = (2 * WEBMERC_HALF_EXTENT) / (ymax - ymin)
    tx = -WEBMERC_HALF_EXTENT - xmin * sx
    ty = -WEBMERC_HALF_EXTENT - ymin * sy
    return np.asarray([sx, sy, tx, ty], dtype=np.float64)   # shape (4,)

def save_affine(path: str, coeffs: np.ndarray):
    np.save(path, coeffs)          # produces a 32-byte file

def load_affine(path: str) -> np.ndarray:
    return np.load(path)           # returns the same (4,) array

def apply_affine(xy: np.ndarray, a: np.ndarray) -> np.ndarray:
    sx, sy, tx, ty = a
    x = xy[:, 0] * sx + tx
    y = -xy[:, 1] * sy - ty        # flip Y
    return np.column_stack([x, y])

# ---------------------------------------------------------------------------
# Postgres helpers

def copy_batch(cur, table: str, rows):
    pge.execute_values(
        cur,
        f"INSERT INTO {table} (id, label, cl1, cl1_label, cl2, cl2_label, cl3, cl3_label, geom) VALUES %s",
        rows,
        template="(%s,%s,%s,%s,%s,%s,%s,%s,ST_SetSRID(ST_MakePoint(%s,%s),3857))"
    )

# ---------------------------------------------------------------------------
# Main ingestion routine

def ingest(emb_file: str, meta_file: str, reference: bool, fit: bool, replace: bool):
    # -----------------------------------------------------------------------
    # 1. Load data files
    print(f"Loading {emb_file} + {meta_file}...")
    vecs  = np.load(emb_file)
    with open(meta_file, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    assert len(vecs) == len(meta), "Embedding / metadata length mismatch"

    # -----------------------------------------------------------------------
    # 2. UMAP 2-D coordinates
    if fit:
        print("Fitting UMAP model...")
        umap_model = fit_umap(vecs)
        joblib.dump(umap_model, UMAP_MODEL_PATH)
    else:
        print("Loading UMAP model...")
        umap_model = joblib.load(UMAP_MODEL_PATH)

    print("Computing UMAP 2-D coordinates...")
    xy = umap_transform(umap_model, vecs)

    # -----------------------------------------------------------------------
    # 3. Affine transform → EPSG:3857
    if fit:
        print("Fitting affine transform...")
        affine = compute_affine(xy)     # ndarray (4,)
        save_affine(AFFINE_PATH, affine)
    else:
        print("Loading affine transform...")
        affine = load_affine(AFFINE_PATH)

    print("Applying affine transform to UMAP 2-D coordinates...")
    xy3857 = apply_affine(xy, affine)

    # -----------------------------------------------------------------------
    # 4. Write to Postgres
    print("Ingesting into Postgres...")
    conn = psycopg2.connect(PG_DSN)
    conn.autocommit = False
    cur  = conn.cursor()

    table = "reference" if reference else "overlay"
    if replace:
        cur.execute(f"DELETE FROM {table}")
        conn.commit()

    rows = []
    for idx, (pt, md) in tqdm.tqdm(enumerate(zip(xy3857.tolist(), meta), start=1)):
        rows.append((
            idx,
            md["name"],
            md["cl1"],
            md["cl1_label"],
            md["cl2"],
            md["cl2_label"],
            md["cl3"],
            md["cl3_label"],
            pt[0],
            pt[1]
        ))
        if len(rows) >= BATCH_SIZE:
            copy_batch(cur, table, rows)
            conn.commit()
            rows.clear()

    if rows:
        copy_batch(cur, table, rows)
        conn.commit()

    # refresh the materialised views so counts are up-to-date
    print("Refreshing materialized views...")
    for mv in ("reference_cl1", "reference_cl2", "reference_cl3"):
        cur.execute(f"REFRESH MATERIALIZED VIEW {mv}")
    conn.commit()
    cur.close()
    conn.close()
    print(f"{emb_file}: ingested {len(vecs):,} rows")

# ---------------------------------------------------------------------------
# CLI

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-file",   required=True, help=".npy embeddings")
    ap.add_argument("--meta-file",  required=True, help="metadata JSON")
    ap.add_argument("--reference",  action="store_true", help="store this set as reference - otherwise overlay")
    ap.add_argument("--fit",  action="store_true", help="fit UMAP + affine on this set")
    ap.add_argument("--replace",  action="store_true", help="replace existing data")
    args = ap.parse_args()

    ingest(args.emb_file, args.meta_file, args.reference, args.fit, args.replace)
