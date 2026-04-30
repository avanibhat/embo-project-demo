"""
05_journal_preprint_analysis.py
--------------------------------
Step 5: Assign BioRxiv preprints to journals via embedding similarity,
        then overlay member/candidate enrichment on preprint clusters.

What this does (real pipeline):
    - Loads ~500k BioRxiv preprint embeddings (SODa model)
    - Computes preprint × journal cosine similarity matrix
    - Sweeps similarity thresholds (0.1–1.0) → coverage curve
    - At threshold=0.4: assigns each preprint to its most similar journal
    - Attaches L1/L2/L3 cluster labels from the journal hierarchy
    - Compares member/candidate cluster distribution vs preprint baseline
    - Saves: cluster_L{1,2,3}_preprints.html (mirrored bars)

With synthetic data:
    - 500 synthetic preprints, same algorithm

Usage:
    python pipeline/05_journal_preprint_analysis.py
    python pipeline/05_journal_preprint_analysis.py --data-dir data/synthetic --threshold 0.3
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_preprints(data_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    emb = np.load(data_dir / "preprint_embeddings.npy")
    meta = pd.read_parquet(data_dir / "preprint_metadata.parquet")
    print(f"Loaded {len(emb)} preprints (dim={emb.shape[1]})")
    return emb, meta


def load_journal_embeddings(data_dir: Path) -> tuple[np.ndarray, list[str]]:
    emb_dir = data_dir / "journal_embeddings"
    names, vecs = [], []
    for fpath in sorted(emb_dir.glob("*_embedding.npy")):
        names.append(fpath.stem.replace("_embedding", ""))
        vecs.append(np.load(fpath))
    return np.stack(vecs), names


# ---------------------------------------------------------------------------
# Coverage curve
# ---------------------------------------------------------------------------

def coverage_by_threshold(
    sim_matrix: np.ndarray,
    thresholds: np.ndarray = None,
) -> pd.DataFrame:
    """
    For each threshold: fraction of preprints whose best journal score ≥ threshold.
    Mirrors emboplanet_journal_preprint.ipynb coverage analysis.
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.01, 0.05)
    best_sim = sim_matrix.max(axis=1)
    rows = [{"threshold": t, "coverage": float((best_sim >= t).mean())}
            for t in thresholds]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

def assign_preprints_to_journals(
    sim_matrix: np.ndarray,
    journal_names: list[str],
    threshold: float,
) -> tuple[list[str | None], list[float]]:
    """Assign each preprint to best journal if similarity ≥ threshold."""
    best_idx = sim_matrix.argmax(axis=1)
    best_sim = sim_matrix[np.arange(len(sim_matrix)), best_idx]
    assigned = [
        journal_names[i] if best_sim[j] >= threshold else None
        for j, i in enumerate(best_idx)
    ]
    return assigned, best_sim.tolist()


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_coverage_curve(df_coverage: pd.DataFrame, out_path: Path) -> None:
    try:
        import plotly.express as px
    except ImportError:
        return
    fig = px.line(
        df_coverage, x="threshold", y="coverage",
        title="Preprint coverage by similarity threshold",
        labels={"coverage": "Fraction of preprints assigned", "threshold": "Cosine similarity threshold"},
        markers=True,
        width=700, height=400,
    )
    fig.add_vline(x=0.4, line_dash="dash", annotation_text="threshold=0.4")
    fig.write_html(str(out_path))
    print(f"  Saved → {out_path}")


def plot_cluster_preprints(
    df_preprints: pd.DataFrame,
    df_members: pd.DataFrame,
    cluster_col: str,
    title: str,
    out_path: Path,
) -> None:
    """
    Mirrored bar: preprints (background, left) vs members+candidates (right).
    Mirrors cluster_L{1,2,3}_preprints.html from the real pipeline output.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    assigned = df_preprints.dropna(subset=[cluster_col])
    preprint_counts = assigned[cluster_col].value_counts(normalize=True)
    member_counts = df_members[df_members["source_type"] == "member"][cluster_col].value_counts(normalize=True)
    candidate_counts = df_members[df_members["source_type"] == "candidate"][cluster_col].value_counts(normalize=True)

    clusters = sorted(set(preprint_counts.index) | set(member_counts.index) | set(candidate_counts.index))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=clusters,
        x=[-preprint_counts.get(c, 0) for c in clusters],
        name="Preprints (background)",
        orientation="h",
        marker_color="lightsteelblue",
    ))
    fig.add_trace(go.Bar(
        y=clusters,
        x=[member_counts.get(c, 0) for c in clusters],
        name="Members",
        orientation="h",
        marker_color="steelblue",
    ))
    fig.add_trace(go.Bar(
        y=clusters,
        x=[candidate_counts.get(c, 0) for c in clusters],
        name="Candidates",
        orientation="h",
        marker_color="coral",
        visible="legendonly",
    ))
    fig.update_layout(
        title=title,
        barmode="overlay",
        bargap=0.15,
        width=900, height=500,
    )
    fig.write_html(str(out_path))
    print(f"  Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_dir: Path, out_dir: Path, threshold: float = 0.4) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 5: Journal–Preprint Analysis ===")

    # Load
    preprint_emb, df_meta = load_preprints(data_dir)
    journal_matrix, journal_names = load_journal_embeddings(data_dir)
    df_hierarchy = pd.read_parquet(data_dir / "topic_dendrogram.parquet")
    df_members = pd.read_csv(data_dir / "journal_clusters_member_assignment.csv")
    df_members = df_members[df_members["source_type"].isin(["member", "candidate"])]

    # Similarity matrix (preprints × journals)
    print("  Computing preprint × journal similarity matrix...")
    sim = cosine_similarity(preprint_emb, journal_matrix)   # (n_preprints, n_journals)

    # Coverage curve
    df_coverage = coverage_by_threshold(sim)
    print(f"  Coverage at threshold={threshold:.2f}: {df_coverage.loc[(df_coverage['threshold'] - threshold).abs().idxmin(), 'coverage']:.1%}")
    plot_coverage_curve(df_coverage, out_dir / "preprint_coverage_by_threshold.html")

    # Assign preprints at chosen threshold
    assigned_journals, best_sims = assign_preprints_to_journals(sim, journal_names, threshold)
    df_meta = df_meta.copy()
    df_meta["assigned_journal"] = assigned_journals
    df_meta["similarity"] = best_sims
    n_assigned = sum(j is not None for j in assigned_journals)
    print(f"  Assigned {n_assigned}/{len(assigned_journals)} preprints at threshold={threshold}")

    # Attach hierarchy
    df_assigned = df_meta.dropna(subset=["assigned_journal"]).copy()
    df_assigned = df_assigned.merge(
        df_hierarchy.rename(columns={"journal": "assigned_journal"}),
        on="assigned_journal",
        how="left",
    )

    # Cluster plots
    for level in ["cluster_names_L1", "cluster_names_L2", "cluster_names_L3"]:
        if level not in df_assigned.columns or level not in df_members.columns:
            continue
        short = level.split("_")[-1]
        plot_cluster_preprints(
            df_preprints=df_assigned,
            df_members=df_members,
            cluster_col=level,
            title=f"Preprints vs Members/Candidates — {short}",
            out_path=out_dir / f"cluster_{short}_preprints.html",
        )

    # Save assigned preprints
    df_assigned.to_parquet(out_dir / "preprint_assignments.parquet", index=False)
    print(f"  Saved preprint assignments → {out_dir}/preprint_assignments.parquet")
    print("Step 5 complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Journal-preprint similarity and coverage")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Similarity threshold for preprint-journal assignment")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, args.threshold)
