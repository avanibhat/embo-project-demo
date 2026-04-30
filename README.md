# EMBO Scientific Landscape Analysis

A data pipeline for mapping the scientific landscape of life science researchers using
publication embeddings — built during an internship at [EMBO](https://www.embo.org/), the European Molecular Biology Organization.

---

## What this project does

EMBO elects outstanding life scientists as Members and Fellows. Every year, a pool of
candidates is evaluated against the existing membership. A core question is:

> *Where do candidates sit in the broader scientific landscape — and how does that compare to current members?*

This project answers that question by representing each researcher as a vector in
semantic space (the mean embedding of their publications), then analysing how members,
candidates, and the general research community distribute across scientific subfields
and journal clusters.

### The approach in one picture

```
Publications (titles + abstracts)
        │
        ▼
  SODa embedding model          ← EMBO's own PubMedBERT-based model
  (EMBO/soda-embed on HuggingFace)
        │
        ▼
  Mean vector per researcher    ← one point per author in 768-dim space
        │
        ├──▶  UMAP 2D projection  ──▶  interactive author landscape
        │
        ├──▶  Journal hierarchy   ──▶  cosine similarity → agglomerative clustering
        │         (L1 / L2 / L3)         → 3-level dendrogram cut at 0.7 / 0.5 / 0.4
        │
        └──▶  Enrichment analysis ──▶  members vs candidates vs 50k background authors
                                        fold enrichment per subfield / journal cluster
```

---

## Pipeline

The analysis is split into five sequential steps, each a standalone Python script:

| Step | Script | What it does |
|------|--------|-------------|
| 1 | `pipeline/01_build_author_landscape.py` | Load author embeddings → PCA → UMAP 2D projection → save visualisation cache |
| 2 | `pipeline/02_build_journal_hierarchy.py` | Compute journal–journal cosine similarity → agglomerative clustering → cut dendrogram at 3 levels |
| 3 | `pipeline/03_journal_author_similarity.py` | Assign each author (member / candidate / background) to their most similar journal via cosine argmax |
| 4 | `pipeline/04_enrichment_analysis.py` | Compare subfield distributions: observed vs expected, fold enrichment per group |
| 5 | `pipeline/05_journal_preprint_analysis.py` | Assign BioRxiv preprints to journal clusters; plot coverage by similarity threshold |

### Core library (`lib/`)

| Module | Purpose |
|--------|---------|
| `soda_embed.py` + `soda_twin.py` | Wrapper around the SODa/PubMedBERT embedding model |
| `dimred.py` | PCA + UMAP dimensionality reduction |
| `cluster.py` | KMeans clustering |
| `enrichment.py` | Hypergeometric enrichment statistics |
| `journal_enrichment.py` | Fisher exact test + BH FDR correction for journal-cluster enrichment |
| `visualization.py` | Plotly-based interactive figures (heatmaps, globes, scatter) |
| `alex.py` | OpenAlex API client |
| `extraction.py` + `validation.py` | LLM-based publication extraction + hallucination check |
| `ingest.py` | Load embeddings into PostGIS + pgvector for tile-based map serving |

### Data ingestion scripts (`scripts/`)

| Script | Purpose |
|--------|---------|
| `data_extraction.py` | Parse raw candidate text → structured publication list using an LLM |
| `gap_filling.py` | Fill missing DOIs via OpenAlex → PubMed → Google → agentic web search (with SQLite cache for resumability) |

---

## Outputs

### Journal hierarchy (`figures_journal/`)

The ~130 EMBO-relevant journals are clustered into a 3-level hierarchy based on the
cosine similarity of their mean paper embeddings:

| Figure | Description |
|--------|-------------|
| `journal_dendrogram_3cuts.png` | Dendrogram with cut lines at distances 0.7 / 0.5 / 0.4 |
| `journal_cluster_tree_horizontal.html` | Interactive L1 → L2 → L3 → journal tree |
| `journal_similarity_matrix.html` | Full journal × journal cosine similarity heatmap |
| `multi_journal_3d_threshold_0_4.html` | 3D globe with journals coloured by cluster |

### Enrichment analysis (`data/enrichment_plots/`)

- **Observed vs expected**: fraction of members / candidates in each subfield vs the 50k background
- **Fold enrichment**: how much over- or under-represented each subfield is per group
- **Cluster-level enrichment**: same analysis at L1 / L2 / L3 journal cluster granularity

### Author–journal assignment (`data/`)

Each researcher is assigned to their single most similar journal (cosine argmax).
The mirrored bar charts show members (left) vs candidates (right) per cluster at
each level of the hierarchy.

---

## Data

Real EMBO membership data is confidential and not included in this repository.
All data here is **synthetically generated** to demonstrate the pipeline.

### Generate synthetic data

```bash
python data/generate_synthetic_data.py
```

This creates:
- `data/authors.parquet` — 1 000 synthetic researchers with 64-dim embeddings
- `data/provenance.parquet` — subfield / field labels per author
- `data/journal_embeddings/` — 20 synthetic journal embeddings
- `data/preprint_embeddings.npy` — 500 synthetic BioRxiv preprints
- `data/embo_author_profiles.parquet` — 80 synthetic members + 80 candidates

### Schema (matches real pipeline)

| File | Key columns |
|------|-------------|
| `authors.parquet` | `author_id`, `mean_vec` (embedding array) |
| `provenance.parquet` | `author_id`, `topic`, `subfield`, `field` |
| `embo_author_profiles.parquet` | `author_id`, `author_name`, `source_type` (member/candidate), `mean_vec` |
| `journal_embeddings/*.npy` | one file per journal, shape `(embed_dim,)` |
| `preprint_embeddings.npy` | shape `(n_preprints, embed_dim)` |

---

## Running the pipeline

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python data/generate_synthetic_data.py

# 3. Run each step in order
python pipeline/01_build_author_landscape.py
python pipeline/02_build_journal_hierarchy.py
python pipeline/03_journal_author_similarity.py
python pipeline/04_enrichment_analysis.py
python pipeline/05_journal_preprint_analysis.py
```

All scripts default to `data/` for inputs and outputs. Pass `--help` to any script
to see available options (e.g. `--data-dir`, `--out-dir`, `--threshold`).

---

## Tech stack

- **Embeddings**: [EMBO/soda-embed](https://huggingface.co/EMBO/soda-embed) (PubMedBERT fine-tuned with Barlow Twins)
- **Data sources**: [OpenAlex](https://openalex.org/), [BioRxiv API](https://api.biorxiv.org/)
- **Dimensionality reduction**: scikit-learn PCA + UMAP
- **Clustering**: scipy agglomerative (journal hierarchy), scikit-learn KMeans (preprint landscape)
- **Statistics**: hypergeometric test, Fisher exact + BH FDR (statsmodels)
- **Visualisation**: Plotly (interactive HTML), Matplotlib (static figures)
- **Infrastructure**: Docker + PostgreSQL/PostGIS + pgvector + Martin tile server + deck.gl

---

## Testing

```bash
python -m pytest test/
```

---

## License

GNU General Public License v3
