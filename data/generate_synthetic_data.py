"""
generate_synthetic_data.py
--------------------------
Generates synthetic data that mirrors the schema of the real EMBO pipeline data.
All values are randomly generated — no real author, candidate, or publication data.

Run:
    python data/synthetic/generate_synthetic_data.py

Outputs (written to data/synthetic/):
    authors.parquet              - 1000 synthetic last authors with mean embeddings
    provenance.parquet           - per-author topic/subfield/field assignments
    journal_embeddings/          - 20 journal embedding .npy files (64-dim)
    preprint_embeddings.npy      - 500 preprint embeddings
    preprint_metadata.parquet    - preprint titles, dois, journals
    embo_author_profiles.parquet - 80 members + 80 candidates drawn from authors
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

OUT = Path(__file__).parent
EMBED_DIM = 64          # real data uses 768 (SODa/PubMedBERT); 64 is enough to demo
N_AUTHORS = 1000
N_JOURNALS = 20
N_PREPRINTS = 500
N_MEMBERS = 80
N_CANDIDATES = 80

# Life science subfields (mirrors OpenAlex taxonomy used in real pipeline)
SUBFIELDS = [
    "Molecular Biology", "Cell Biology", "Genetics", "Biochemistry",
    "Structural Biology", "Neuroscience", "Developmental Biology",
    "Immunology", "Evolutionary Biology", "Biophysics",
    "Cancer Biology", "Microbiology",
]
FIELDS = {
    "Molecular Biology": "Life Sciences",
    "Cell Biology": "Life Sciences",
    "Genetics": "Life Sciences",
    "Biochemistry": "Life Sciences",
    "Structural Biology": "Life Sciences",
    "Neuroscience": "Life Sciences",
    "Developmental Biology": "Life Sciences",
    "Immunology": "Life Sciences",
    "Evolutionary Biology": "Life Sciences",
    "Biophysics": "Life Sciences",
    "Cancer Biology": "Life Sciences",
    "Microbiology": "Life Sciences",
}
JOURNALS = [
    "nature", "science", "cell", "embo_journal", "nature_methods",
    "pnas", "elife", "plos_biology", "genome_biology", "molecular_cell",
    "developmental_cell", "journal_of_cell_biology", "nature_cell_biology",
    "nature_genetics", "genome_research", "plos_genetics", "neuron",
    "journal_of_neuroscience", "immunity", "current_biology",
]

# ---------------------------------------------------------------------------
# 1. Author embeddings (df_meanvec equivalent)
# ---------------------------------------------------------------------------
# Cluster authors loosely by subfield so similarity structure is meaningful
subfield_centers = rng.standard_normal((len(SUBFIELDS), EMBED_DIM))
author_subfield_idx = rng.integers(0, len(SUBFIELDS), size=N_AUTHORS)
author_vecs = subfield_centers[author_subfield_idx] + rng.standard_normal((N_AUTHORS, EMBED_DIM)) * 0.4
# L2-normalise (mirrors SODa embeddings which are unit-norm)
author_vecs /= np.linalg.norm(author_vecs, axis=1, keepdims=True)

author_ids = [f"A{i:05d}" for i in range(N_AUTHORS)]
first_names = ["Alice","Bob","Carlos","Diana","Erik","Fatima","Georg","Hana","Ivan","Jia"] * 100
last_names  = ["Smith","Müller","Lopez","Chen","Kim","Patel","Dubois","Rossi","Johansson","Nakamura"] * 100
author_names = [f"{first_names[i]} {last_names[i]}" for i in range(N_AUTHORS)]

df_meanvec = pd.DataFrame({
    "author_id": author_ids,
    "mean_vec": list(author_vecs),
})
df_meanvec.to_parquet(OUT / "authors.parquet", index=False)
print(f"Saved authors.parquet  ({N_AUTHORS} authors, {EMBED_DIM}-dim embeddings)")

# ---------------------------------------------------------------------------
# 2. Provenance  (topic/subfield/field per author — mimics per-paper provenance)
# ---------------------------------------------------------------------------
topics = [f"Topic: {SUBFIELDS[i]} #{rng.integers(1,10)}" for i in author_subfield_idx]
subfields = [SUBFIELDS[i] for i in author_subfield_idx]
fields = [FIELDS[s] for s in subfields]

df_provenance = pd.DataFrame({
    "author_id": author_ids,
    "topic": topics,
    "subfield": subfields,
    "field": fields,
})
df_provenance.to_parquet(OUT / "provenance.parquet", index=False)
print(f"Saved provenance.parquet")

# ---------------------------------------------------------------------------
# 3. Journal embeddings  (one .npy per journal, shape = (EMBED_DIM,))
# Journal centres are blends of subfield centres so hierarchy emerges naturally
# ---------------------------------------------------------------------------
journal_dir = OUT / "journal_embeddings"
journal_dir.mkdir(exist_ok=True)

journal_vecs = {}
for j, jname in enumerate(JOURNALS):
    # Each journal is a mix of 1-3 subfields
    sf_idx = rng.choice(len(SUBFIELDS), size=rng.integers(1, 4), replace=False)
    v = subfield_centers[sf_idx].mean(axis=0) + rng.standard_normal(EMBED_DIM) * 0.2
    v /= np.linalg.norm(v)
    journal_vecs[jname] = v
    np.save(journal_dir / f"{jname}_embedding.npy", v)

print(f"Saved {N_JOURNALS} journal embeddings to {journal_dir}/")

# ---------------------------------------------------------------------------
# 4. Preprints (BioRxiv-style)
# ---------------------------------------------------------------------------
preprint_sf_idx = rng.integers(0, len(SUBFIELDS), size=N_PREPRINTS)
preprint_vecs = subfield_centers[preprint_sf_idx] + rng.standard_normal((N_PREPRINTS, EMBED_DIM)) * 0.5
preprint_vecs /= np.linalg.norm(preprint_vecs, axis=1, keepdims=True)
np.save(OUT / "preprint_embeddings.npy", preprint_vecs)

preprint_dois = [f"10.1101/2024.01.{i:05d}" for i in range(N_PREPRINTS)]
preprint_titles = [f"Synthetic preprint on {SUBFIELDS[preprint_sf_idx[i]]} #{i}" for i in range(N_PREPRINTS)]
df_preprints = pd.DataFrame({
    "doi": preprint_dois,
    "title": preprint_titles,
    "subfield": [SUBFIELDS[i] for i in preprint_sf_idx],
    "field": [FIELDS[SUBFIELDS[i]] for i in preprint_sf_idx],
})
df_preprints.to_parquet(OUT / "preprint_metadata.parquet", index=False)
print(f"Saved preprint_embeddings.npy and preprint_metadata.parquet ({N_PREPRINTS} preprints)")

# ---------------------------------------------------------------------------
# 5. EMBO author profiles  (members + candidates)
# Members and candidates are drawn from existing authors but biased toward
# certain subfields to create realistic enrichment signal
# ---------------------------------------------------------------------------
# Bias members toward Structural Biology, Molecular Biology, Cell Biology
member_sf_bias = [SUBFIELDS.index(s) for s in ["Structural Biology","Molecular Biology","Cell Biology"]]
member_pool = np.where(np.isin(author_subfield_idx, member_sf_bias))[0]
candidate_sf_bias = [SUBFIELDS.index(s) for s in ["Genetics","Genomics","Neuroscience","Biochemistry"] if s in SUBFIELDS]
if not candidate_sf_bias:
    candidate_sf_bias = list(range(len(SUBFIELDS)))

member_idx = rng.choice(member_pool, size=min(N_MEMBERS, len(member_pool)), replace=False)
remaining = np.setdiff1d(np.arange(N_AUTHORS), member_idx)
candidate_idx = rng.choice(remaining, size=N_CANDIDATES, replace=False)

records = []
for idx in member_idx:
    records.append({
        "author_id": author_ids[idx],
        "author_name": author_names[idx],
        "embo_person_id": f"MP{idx:05d}",
        "source_type": "member",
        "subfield": subfields[idx],
        "field": fields[idx],
        "mean_vec": author_vecs[idx],
    })
for idx in candidate_idx:
    records.append({
        "author_id": author_ids[idx],
        "author_name": author_names[idx],
        "embo_person_id": f"CP{idx:05d}",
        "source_type": "candidate",
        "subfield": subfields[idx],
        "field": fields[idx],
        "mean_vec": author_vecs[idx],
    })

df_profiles = pd.DataFrame(records)
df_profiles.to_parquet(OUT / "embo_author_profiles.parquet", index=False)
print(f"Saved embo_author_profiles.parquet ({N_MEMBERS} members, {N_CANDIDATES} candidates)")
print("\nAll synthetic data generated. Run the pipeline scripts next.")
