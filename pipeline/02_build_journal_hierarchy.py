"""
02_build_journal_hierarchy.py
------------------------------
Step 2: Build a 3-level journal hierarchy from embedding similarity.

What this does (real pipeline):
    - Loads per-journal embeddings (one .npy per journal, ~130 journals)
    - Computes journal × journal cosine similarity matrix
    - Agglomerative clustering (average linkage) on 1 - similarity
    - Cuts dendrogram at 3 distances → L1 (coarse), L2, L3 (fine) clusters
    - Saves hierarchy as topic_dendrogram.xlsx and interactive HTML plots

With synthetic data:
    - 20 synthetic journals from data/synthetic/journal_embeddings/
    - Same algorithm, smaller scale

Usage:
    python pipeline/02_build_journal_hierarchy.py
    python pipeline/02_build_journal_hierarchy.py --data-dir data/synthetic
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_journal_embeddings(journal_dir: Path, exclude: set = None) -> tuple[dict, list]:
    """Load all *_embedding.npy files from journal_dir."""
    exclude = exclude or set()
    journal_embeddings = {}
    for fpath in sorted(journal_dir.glob("*_embedding.npy")):
        name = fpath.stem.replace("_embedding", "")
        if name in exclude:
            continue
        journal_embeddings[name] = np.load(fpath)

    journal_names = list(journal_embeddings.keys())
    print(f"Loaded {len(journal_names)} journal embeddings from {journal_dir}")
    return journal_embeddings, journal_names


def compute_similarity_matrix(journal_embeddings: dict, journal_names: list) -> np.ndarray:
    """Stack embeddings and compute pairwise cosine similarity."""
    matrix = np.stack([journal_embeddings[n] for n in journal_names])
    sim = cosine_similarity(matrix)
    np.fill_diagonal(sim, 1.0)
    return sim


def build_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """Convert similarity → distance, then run average-linkage clustering."""
    dist = np.clip(1.0 - similarity_matrix, 0, None)
    condensed = squareform(dist, checks=False)
    lnk = linkage(condensed, method="average")
    return lnk


def cut_hierarchy(
    lnk: np.ndarray,
    journal_names: list,
    cut_distances: tuple[float, float, float] = (0.7, 0.5, 0.4),
) -> pd.DataFrame:
    """
    Cut dendrogram at 3 distance thresholds, matching journal_hierarchy.ipynb exactly.

    Distances are in (1 - cosine_similarity) space:
        0.7 → L1 (loose / broadest domains, min similarity ≥ 0.30)
        0.5 → L2 (medium fields,             min similarity ≥ 0.50)
        0.4 → L3 (fine clusters,             min similarity ≥ 0.60)

    For small datasets the distances are scaled so they fall within the
    actual range of the linkage matrix.
    """
    # Scale cut distances to the actual linkage range so they always produce splits
    max_dist = lnk[:, 2].max()
    distances = sorted(cut_distances, reverse=True)  # [0.7, 0.5, 0.4]

    # If the dataset is small, distances may be below the linkage scale — scale them
    if max_dist < distances[2]:
        scale = max_dist / distances[2]
        distances = [d * scale for d in distances]

    labels_L1 = fcluster(lnk, t=distances[0], criterion="distance")
    labels_L2 = fcluster(lnk, t=distances[1], criterion="distance")
    labels_L3 = fcluster(lnk, t=distances[2], criterion="distance")

    n_L1, n_L2, n_L3 = len(set(labels_L1)), len(set(labels_L2)), len(set(labels_L3))
    print(f"  Cut at {distances[0]:.2f} → L1: {n_L1} clusters  (min similarity ≥ {1-distances[0]:.2f})")
    print(f"  Cut at {distances[1]:.2f} → L2: {n_L2} clusters  (min similarity ≥ {1-distances[1]:.2f})")
    print(f"  Cut at {distances[2]:.2f} → L3: {n_L3} clusters  (min similarity ≥ {1-distances[2]:.2f})")

    df = pd.DataFrame({
        "journal": journal_names,
        f"cluster_dist_{cut_distances[0]}": labels_L1,
        f"cluster_dist_{cut_distances[1]}": labels_L2,
        f"cluster_dist_{cut_distances[2]}": labels_L3,
        "cluster_id_L1": labels_L1,
        "cluster_id_L2": labels_L2,
        "cluster_id_L3": labels_L3,
    })

    df["cluster_names_L1"] = df["cluster_id_L1"].map(lambda x: f"Domain {x}")
    df["cluster_names_L2"] = df["cluster_id_L2"].map(lambda x: f"Field {x}")
    df["cluster_names_L3"] = df["cluster_id_L3"].map(lambda x: f"Cluster {x}")

    return df


def plot_similarity_heatmap(sim: np.ndarray, journal_names: list, out_path: Path) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    fig = go.Figure(data=go.Heatmap(
        z=sim,
        x=journal_names,
        y=journal_names,
        colorscale="RdBu",
        zmin=-1, zmax=1,
        colorbar=dict(title="Cosine similarity"),
    ))
    fig.update_layout(
        title="Journal–Journal Cosine Similarity Matrix",
        width=800, height=800,
        xaxis=dict(tickangle=-45),
    )
    fig.write_html(str(out_path))
    print(f"  Saved similarity matrix → {out_path}")


def plot_dendrogram_with_3cuts(
    lnk: np.ndarray,
    journal_names: list,
    cut_distances: tuple[float, float, float],
    out_path: Path,
) -> None:
    """
    Dendrogram with 3 coloured horizontal cut lines.
    Matches journal_hierarchy.ipynb → figures_journal/journal_dendrogram_3cuts.png
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    d_loose, d_medium, d_tight = sorted(cut_distances, reverse=True)
    n_L1 = len(set(fcluster(lnk, d_loose,  criterion="distance")))
    n_L2 = len(set(fcluster(lnk, d_medium, criterion="distance")))
    n_L3 = len(set(fcluster(lnk, d_tight,  criterion="distance")))

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.set_title(
        f"Journal Hierarchy Dendrogram\n"
        f"Cuts at {d_loose} ({n_L1} clusters) | {d_medium} ({n_L2} clusters) | {d_tight} ({n_L3} clusters)",
        fontsize=14,
    )
    ax.set_ylabel("Distance (1 – cosine similarity)")
    dendrogram(lnk, labels=journal_names, ax=ax, leaf_rotation=90, leaf_font_size=8,
               color_threshold=d_tight * 0.9)

    ax.axhline(y=d_loose,  color="green", linestyle="--", linewidth=2,
               label=f"L1: dist={d_loose} ({n_L1} clusters)")
    ax.axhline(y=d_medium, color="blue",  linestyle="--", linewidth=2,
               label=f"L2: dist={d_medium} ({n_L2} clusters)")
    ax.axhline(y=d_tight,  color="red",   linestyle="--", linewidth=2,
               label=f"L3: dist={d_tight} ({n_L3} clusters)")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved dendrogram (3 cuts) → {out_path}")


def plot_cluster_tree_horizontal(df_hierarchy: pd.DataFrame, out_path: Path) -> None:
    """
    Interactive horizontal tree: L1 → L2 → L3 → journals.
    Matches journal_hierarchy.ipynb → figures_journal/journal_cluster_tree_horizontal.html
    """
    try:
        import plotly.graph_objects as go
        from collections import defaultdict
    except ImportError:
        return

    col_L1, col_L2, col_L3 = "cluster_id_L1", "cluster_id_L2", "cluster_id_L3"
    color_map = {1: "#4A90E2", 2: "#50C878", 3: "#FFA500", 4: "#E8E8E8"}

    node_info = {}   # int id → dict
    edges = []       # (str_id_src, str_id_dst)
    node_id = 0

    def add_node(id_str, label, level, size):
        nonlocal node_id
        node_info[node_id] = {"id_str": id_str, "label": label, "level": level, "size": size}
        node_id += 1
        return node_id - 1

    level1_map, level2_map, level3_map = {}, {}, {}

    for l1, l1g in df_hierarchy.groupby(col_L1):
        nid = add_node(f"L1_{l1}", f"L1 Cluster {l1}<br>({len(l1g)} journals)", 1, len(l1g))
        level1_map[l1] = nid
        for l2, l2g in l1g.groupby(col_L2):
            nid2 = add_node(f"L2_{l1}_{l2}", f"L2 Cluster {l2}<br>({len(l2g)} journals)", 2, len(l2g))
            level2_map[(l1, l2)] = nid2
            edges.append((node_info[level1_map[l1]]["id_str"], node_info[nid2]["id_str"]))
            for l3, l3g in l2g.groupby(col_L3):
                nid3 = add_node(f"L3_{l1}_{l2}_{l3}", f"L3 Cluster {l3}<br>({len(l3g)} journals)", 3, len(l3g))
                level3_map[(l1, l2, l3)] = nid3
                edges.append((node_info[nid2]["id_str"], node_info[nid3]["id_str"]))
                for journal in l3g["journal"].tolist():
                    jnid = add_node(f"J_{l1}_{l2}_{l3}_{journal}", journal, 4, 1)
                    edges.append((node_info[nid3]["id_str"], node_info[jnid]["id_str"]))

    # Position nodes
    by_level = defaultdict(list)
    for nid, info in node_info.items():
        by_level[info["level"]].append(nid)

    x_pos, y_pos, labels, hover, colors = [], [], [], [], []
    id_str_to_pos = {}

    for level in [1, 2, 3, 4]:
        nids = sorted(by_level[level], key=lambda n: node_info[n]["id_str"])
        for idx, nid in enumerate(nids):
            info = node_info[nid]
            x = level - 1
            y = 1 - (idx + 1) / (len(nids) + 1)
            x_pos.append(x); y_pos.append(y)
            labels.append(info["label"])
            hover.append(f"<b>{info['label']}</b><br>Level {level}")
            colors.append(color_map[level])
            id_str_to_pos[info["id_str"]] = (x, y)

    edge_x, edge_y = [], []
    for src, dst in edges:
        if src in id_str_to_pos and dst in id_str_to_pos:
            x0, y0 = id_str_to_pos[src]
            x1, y1 = id_str_to_pos[dst]
            edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                             line=dict(color="#888", width=1), hoverinfo="none"))
    fig.add_trace(go.Scatter(x=x_pos, y=y_pos, mode="markers+text",
                             text=labels, textposition="middle right",
                             marker=dict(color=colors, size=12),
                             hovertext=hover, hoverinfo="text"))
    fig.update_layout(
        title="Journal Hierarchy: L1 → L2 → L3 → Journals",
        showlegend=False, width=1200, height=max(600, node_id * 12),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    fig.write_html(str(out_path))
    print(f"  Saved cluster tree → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 2: Build Journal Hierarchy ===")

    # 1. Load embeddings
    journal_embeddings, journal_names = load_journal_embeddings(
        data_dir / "journal_embeddings"
    )

    # 2. Similarity matrix
    sim = compute_similarity_matrix(journal_embeddings, journal_names)
    plot_similarity_heatmap(sim, journal_names, out_dir / "journal_similarity_matrix.html")

    # 3. Hierarchical clustering
    lnk = build_linkage(sim)
    plot_dendrogram_with_3cuts(lnk, journal_names, (0.7, 0.5, 0.4), out_dir / "journal_dendrogram_3cuts.png")

    # 4. Cut at 3 distances (same as journal_hierarchy.ipynb: 0.7, 0.5, 0.4)
    df_hierarchy = cut_hierarchy(lnk, journal_names, cut_distances=(0.7, 0.5, 0.4))
    # 4b. Interactive horizontal tree diagram (L1 → L2 → L3 → journals)
    plot_cluster_tree_horizontal(df_hierarchy, out_dir / "journal_cluster_tree_horizontal.html")

    print(df_hierarchy.head())

    # 5. Save
    hier_path = out_dir / "topic_dendrogram.parquet"
    df_hierarchy.to_parquet(hier_path, index=False)
    # Also save as Excel to match real pipeline output format
    try:
        df_hierarchy.to_excel(out_dir / "topic_dendrogram.xlsx", index=False)
        print(f"  Saved hierarchy → {out_dir}/topic_dendrogram.xlsx")
    except Exception:
        print(f"  Saved hierarchy → {hier_path}  (xlsx skipped: openpyxl not installed)")

    # 6. Save the similarity matrix for downstream steps
    np.save(out_dir / "journal_similarity_matrix.npy", sim)
    np.save(out_dir / "journal_names.npy", np.array(journal_names))

    print("Step 2 complete.\n")
    return df_hierarchy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build journal hierarchy")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"),
                        help="Directory containing journal_embeddings/")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"),
                        help="Output directory")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
