"""
03_journal_author_similarity.py
--------------------------------
Step 3: Assign each author (member/candidate/background) to their most
        similar journal using cosine similarity between mean embeddings.

What this does (real pipeline):
    - Loads author mean embeddings (df_viz_final_cache.parquet) for 50k last authors
    - Loads EMBO member + candidate profiles (embo_author_profiles.parquet)
    - Loads journal embeddings and the 3-level hierarchy from step 2
    - Computes cosine similarity: each author vector vs every journal vector
    - Takes argmax → top-1 journal assignment per author
    - Assigns L1/L2/L3 cluster labels via the hierarchy
    - Generates a mirrored bar chart: members (left) vs candidates (right) per cluster
    - Saves: journal_clusters_member_assignment.csv

With synthetic data:
    - Runs the same algorithm on 1000 synthetic authors

Usage:
    python pipeline/03_journal_author_similarity.py
    python pipeline/03_journal_author_similarity.py --data-dir data/synthetic
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_author_embeddings(data_dir: Path) -> pd.DataFrame:
    """Load the visualisation cache produced by step 1."""
    path = data_dir / "df_viz_final_cache.parquet"
    df = pd.read_parquet(path)
    print(f"Loaded {len(df)} authors from {path}")
    return df


def load_journal_embeddings(data_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Load journal embedding matrix and ordered names."""
    emb_dir = data_dir / "journal_embeddings"
    names = []
    vecs = []
    for fpath in sorted(emb_dir.glob("*_embedding.npy")):
        names.append(fpath.stem.replace("_embedding", ""))
        vecs.append(np.load(fpath))
    matrix = np.stack(vecs)   # (n_journals, dim)
    print(f"Loaded {len(names)} journal embeddings")
    return matrix, names


def load_hierarchy(data_dir: Path) -> pd.DataFrame:
    """Load the journal hierarchy from step 2."""
    path = data_dir / "topic_dendrogram.parquet"
    df = pd.read_parquet(path)
    return df


def load_profiles(data_dir: Path) -> pd.DataFrame:
    """Load EMBO member/candidate profiles."""
    path = data_dir / "embo_author_profiles.parquet"
    df = pd.read_parquet(path)
    print(f"Loaded {len(df)} profiles ({df['source_type'].value_counts().to_dict()})")
    return df


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def assign_top_journal(
    author_vecs: np.ndarray,
    journal_matrix: np.ndarray,
    journal_names: list[str],
) -> tuple[list[str], list[float]]:
    """Return top-1 journal name and similarity score for each author."""
    sim = cosine_similarity(author_vecs, journal_matrix)   # (n_authors, n_journals)
    best_idx = sim.argmax(axis=1)
    best_sim = sim[np.arange(len(sim)), best_idx]
    top_journals = [journal_names[i] for i in best_idx]
    return top_journals, best_sim.tolist()


def attach_hierarchy(
    df: pd.DataFrame,
    df_hierarchy: pd.DataFrame,
    journal_col: str = "top_1_journal",
) -> pd.DataFrame:
    """Add L1/L2/L3 cluster labels by merging with the hierarchy table."""
    return df.merge(
        df_hierarchy.rename(columns={"journal": journal_col}),
        on=journal_col,
        how="left",
    )


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def mirrored_bar(
    df: pd.DataFrame,
    cluster_col: str,
    title: str,
    out_path: Path,
) -> None:
    """
    Mirrored horizontal bar chart: members on the left, candidates on the right.
    Mirrors the emboplanet_allmem_journal_analysis notebook visualisation.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    members = df[df["source_type"] == "member"][cluster_col].value_counts()
    candidates = df[df["source_type"] == "candidate"][cluster_col].value_counts()
    clusters = sorted(set(members.index) | set(candidates.index))

    m_counts = [members.get(c, 0) for c in clusters]
    c_counts = [candidates.get(c, 0) for c in clusters]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=clusters, x=[-v for v in m_counts],
        name="Members", orientation="h",
        marker_color="steelblue",
    ))
    fig.add_trace(go.Bar(
        y=clusters, x=c_counts,
        name="Candidates", orientation="h",
        marker_color="coral",
    ))
    fig.update_layout(
        title=title,
        barmode="overlay",
        bargap=0.1,
        xaxis=dict(
            tickvals=[-max(m_counts), 0, max(c_counts)],
            ticktext=[str(max(m_counts)), "0", str(max(c_counts))],
        ),
        width=900, height=500,
    )
    fig.write_html(str(out_path))
    print(f"  Saved plot → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 3: Journal–Author Similarity ===")

    # Load inputs
    df_viz = load_author_embeddings(data_dir)
    journal_matrix, journal_names = load_journal_embeddings(data_dir)
    df_hierarchy = load_hierarchy(data_dir)
    df_profiles = load_profiles(data_dir)

    # --- 50k background authors (from viz cache) ---
    bg_vecs = np.stack(df_viz["mean_vec"].values)
    bg_journals, bg_sims = assign_top_journal(bg_vecs, journal_matrix, journal_names)
    df_viz = df_viz.copy()
    df_viz["top_1_journal"] = bg_journals
    df_viz["top_1_similarity"] = bg_sims
    df_viz["source_type"] = "background"

    # --- Members + candidates ---
    profile_vecs = np.stack(df_profiles["mean_vec"].values)
    prof_journals, prof_sims = assign_top_journal(profile_vecs, journal_matrix, journal_names)
    df_profiles = df_profiles.copy()
    df_profiles["top_1_journal"] = prof_journals
    df_profiles["top_1_similarity"] = prof_sims

    # Attach hierarchy to profiles
    df_results = attach_hierarchy(df_profiles, df_hierarchy)

    # Save
    out_csv = out_dir / "journal_clusters_member_assignment.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"  Saved assignments → {out_csv}")

    # Plots per hierarchy level
    for level in ["cluster_names_L1", "cluster_names_L2", "cluster_names_L3"]:
        short = level.split("_")[-1]
        mirrored_bar(
            df_results,
            cluster_col=level,
            title=f"Authors per cluster ({short}): Members vs Candidates",
            out_path=out_dir / f"cluster_{short}_members_vs_candidates.html",
        )

    # Summary
    print("\nTop journals (members):")
    print(df_results[df_results["source_type"] == "member"]["top_1_journal"].value_counts().head(5))
    print("\nTop journals (candidates):")
    print(df_results[df_results["source_type"] == "candidate"]["top_1_journal"].value_counts().head(5))

    print("Step 3 complete.\n")
    return df_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign authors to journals via cosine similarity")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"),
                        help="Directory with df_viz_final_cache.parquet, journal_embeddings/, topic_dendrogram.parquet, embo_author_profiles.parquet")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"),
                        help="Output directory")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
