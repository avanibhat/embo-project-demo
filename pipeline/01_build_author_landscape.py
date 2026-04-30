"""
01_build_author_landscape.py
----------------------------
Step 1: Build the author embedding landscape.

What this does (real pipeline):
    - Loads ~50M BioRxiv/OpenAlex articles from SODa parquet files (Dask)
    - Samples 50k last authors by their mean paper embedding (SODa model)
    - Projects embeddings to 2D with UMAP for interactive visualisation
    - Joins with provenance to attach topic/subfield/field labels
    - Saves df_viz_final_cache.parquet for downstream steps

With synthetic data:
    - Loads 1000 authors from data/synthetic/authors.parquet
    - Runs PCA → UMAP to 2D
    - Joins provenance for subfield labels
    - Saves data/synthetic/df_viz_final_cache.parquet

Usage:
    python pipeline/01_build_author_landscape.py
    python pipeline/01_build_author_landscape.py --data-dir data/synthetic --n-authors 1000
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from lib.dimred import DimRed, Project


def load_authors(data_dir: Path, n_authors: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load author mean vectors and provenance labels."""
    df_meanvec = pd.read_parquet(data_dir / "authors.parquet")
    df_provenance = pd.read_parquet(data_dir / "provenance.parquet")

    if n_authors and n_authors < len(df_meanvec):
        df_meanvec = df_meanvec.sample(n=n_authors, random_state=42).reset_index(drop=True)

    print(f"Loaded {len(df_meanvec)} authors  (embedding dim: {len(df_meanvec['mean_vec'].iloc[0])})")
    return df_meanvec, df_provenance


def build_2d_landscape(vecs: np.ndarray, n_pca_components: int = 32) -> np.ndarray:
    """
    PCA → UMAP pipeline.
    Real pipeline used PCA(50) → UMAP(2) on 768-dim SODa embeddings.
    For 64-dim synthetic data we skip PCA if dim is already small.
    """
    if vecs.shape[1] > n_pca_components:
        print(f"  PCA: {vecs.shape[1]}d → {n_pca_components}d")
        dimred = DimRed(n_components=n_pca_components)
        vecs = dimred.run(vecs)

    print(f"  UMAP: {vecs.shape[1]}d → 2d")
    projector = Project(random_state=42)
    coords_2d, _ = projector.run(vecs)   # run() fits + transforms, returns (flat_2d, spherical)
    return coords_2d


def build_df_viz_final(
    df_meanvec: pd.DataFrame,
    df_provenance: pd.DataFrame,
    coords_2d: np.ndarray,
) -> pd.DataFrame:
    """Join coordinates with provenance to produce the visualisation cache."""
    df = df_meanvec[["author_id", "mean_vec"]].copy()
    df["x_umap"] = coords_2d[:, 0]
    df["y_umap"] = coords_2d[:, 1]

    # Attach dominant subfield from provenance
    df = df.merge(
        df_provenance[["author_id", "subfield", "field", "topic"]],
        on="author_id",
        how="left",
    )
    df.rename(columns={"subfield": "dominant_subfield", "field": "dominant_field"}, inplace=True)
    return df


def plot_landscape(df: pd.DataFrame, out_path: Path) -> None:
    """Interactive 2D scatter coloured by subfield — saved as HTML."""
    try:
        import plotly.express as px
    except ImportError:
        print("  plotly not installed, skipping plot")
        return

    fig = px.scatter(
        df,
        x="x_umap",
        y="y_umap",
        color="dominant_subfield",
        hover_data=["author_id", "dominant_subfield"],
        title="Author Landscape (2D UMAP) — coloured by subfield",
        width=900,
        height=700,
    )
    fig.update_traces(marker=dict(size=4, opacity=0.7))
    fig.write_html(str(out_path))
    print(f"  Saved landscape plot → {out_path}")


def main(data_dir: Path, n_authors: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Build Author Landscape ===")

    # 1. Load
    df_meanvec, df_provenance = load_authors(data_dir, n_authors)

    # 2. Stack embeddings into a matrix
    vecs = np.stack(df_meanvec["mean_vec"].values)

    # 3. Dimensionality reduction → 2D
    coords_2d = build_2d_landscape(vecs)

    # 4. Build visualisation cache dataframe
    df_viz = build_df_viz_final(df_meanvec, df_provenance, coords_2d)
    print(f"  df_viz_final shape: {df_viz.shape}")

    # 5. Save
    cache_path = out_dir / "df_viz_final_cache.parquet"
    df_viz.to_parquet(cache_path, index=False)
    print(f"  Saved cache → {cache_path}")

    # 6. Interactive plot
    plot_landscape(df_viz, out_dir / "author_landscape_2d.html")

    print("Step 1 complete.\n")
    return df_viz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build author embedding landscape")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"),
                        help="Directory containing authors.parquet and provenance.parquet")
    parser.add_argument("--n-authors", type=int, default=1000,
                        help="Number of authors to sample (0 = all)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"),
                        help="Output directory for cache and figures")
    args = parser.parse_args()
    main(args.data_dir, args.n_authors, args.out_dir)
