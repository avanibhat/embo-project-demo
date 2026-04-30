"""
04_enrichment_analysis.py
--------------------------
Step 4: Subfield and journal-cluster enrichment analysis.

What this does (real pipeline):
    - Compares the subfield distribution of EMBO members and candidates
      against the 50k background last-author population
    - Computes observed vs expected counts and fold enrichment per subfield
    - Runs the same analysis at journal-cluster level (L1/L2/L3)
      using lib/journal_enrichment.py (Fisher exact + BH FDR correction)
    - Saves interactive HTML plots:
        enrichment_plots/enrichment_L{1,2,3}_members_candidates.html
        enrichment_plots/enrichment_L{1,2,3}_fold_members_candidates.html

With synthetic data:
    - Members are biased toward Structural/Molecular/Cell Biology,
      so those subfields should show positive enrichment

Usage:
    python pipeline/04_enrichment_analysis.py
    python pipeline/04_enrichment_analysis.py --data-dir data/synthetic
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from lib.journal_enrichment import run_enrichment


# ---------------------------------------------------------------------------
# Subfield enrichment (simple observed vs expected)
# ---------------------------------------------------------------------------

def subfield_enrichment(
    df_background: pd.DataFrame,
    df_profiles: pd.DataFrame,
    subfield_col: str = "dominant_subfield",
) -> pd.DataFrame:
    """
    For each subfield compute:
        observed  = fraction of group (member/candidate) in that subfield
        expected  = fraction of background in that subfield
        fold      = observed / expected
    """
    bg_counts = df_background[subfield_col].value_counts(normalize=True).rename("bg_fraction")
    all_subfields = bg_counts.index.tolist()

    rows = []
    for source_type in ["member", "candidate"]:
        grp = df_profiles[df_profiles["source_type"] == source_type]
        grp_counts = grp[subfield_col].value_counts(normalize=True)
        for sf in all_subfields:
            obs = grp_counts.get(sf, 0.0)
            exp = bg_counts.get(sf, 1e-9)
            rows.append({
                "subfield": sf,
                "source_type": source_type,
                "observed_fraction": obs,
                "expected_fraction": exp,
                "fold_enrichment": obs / exp if exp > 0 else 0.0,
                "n_group": len(grp),
                "n_in_subfield": int(grp_counts.get(sf, 0) * len(grp)),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_observed_vs_expected(df: pd.DataFrame, title: str, out_path: Path) -> None:
    try:
        import plotly.express as px
    except ImportError:
        return

    fig = px.bar(
        df,
        x="subfield",
        y="observed_fraction",
        color="source_type",
        barmode="group",
        error_y=None,
        title=title,
        labels={"observed_fraction": "Fraction of group", "subfield": "Subfield"},
        width=1000, height=500,
    )
    # Add expected line
    bg_df = df[["subfield", "expected_fraction"]].drop_duplicates()
    import plotly.graph_objects as go
    for _, row in bg_df.iterrows():
        fig.add_shape(
            type="line",
            x0=row["subfield"], x1=row["subfield"],
            y0=0, y1=row["expected_fraction"],
            line=dict(color="black", width=2, dash="dot"),
        )
    fig.update_layout(xaxis_tickangle=-45)
    fig.write_html(str(out_path))
    print(f"  Saved → {out_path}")


def plot_fold_enrichment(df: pd.DataFrame, title: str, out_path: Path) -> None:
    try:
        import plotly.express as px
    except ImportError:
        return

    fig = px.bar(
        df,
        x="subfield",
        y="fold_enrichment",
        color="source_type",
        barmode="group",
        title=title,
        labels={"fold_enrichment": "Fold enrichment (obs/exp)", "subfield": "Subfield"},
        width=1000, height=500,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="black", annotation_text="expected (1×)")
    fig.update_layout(xaxis_tickangle=-45)
    fig.write_html(str(out_path))
    print(f"  Saved → {out_path}")


def plot_cluster_enrichment(df_enr: pd.DataFrame, level: str, out_dir: Path) -> None:
    """Plot enrichment results from lib.journal_enrichment.run_enrichment."""
    try:
        import plotly.express as px
    except ImportError:
        return

    unit_col = {"L1": "cluster_names_L1", "L2": "cluster_names_L2",
                "L3": "cluster_names_L3", "journal": "top_1_journal"}.get(level, "unit")
    if unit_col not in df_enr.columns:
        unit_col = df_enr.columns[0]

    for source_type in ["member", "candidate"]:
        sub = df_enr[df_enr["source_type"] == source_type].copy()
        if sub.empty:
            continue

        # Observed vs expected
        fig = px.bar(
            sub.sort_values("fold_enrichment", ascending=False),
            x=unit_col, y="fold_enrichment",
            color="significant",
            title=f"Fold enrichment {level} — {source_type}s",
            labels={"fold_enrichment": "Fold enrichment"},
            color_discrete_map={True: "firebrick", False: "lightgrey"},
            width=1000, height=500,
        )
        fig.add_hline(y=1.0, line_dash="dash")
        fig.update_layout(xaxis_tickangle=-45)
        fname = out_dir / f"enrichment_{level}_fold_{source_type}s.html"
        fig.write_html(str(fname))
        print(f"  Saved → {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "enrichment_plots"
    plots_dir.mkdir(exist_ok=True)

    print("=== Step 4: Enrichment Analysis ===")

    # Load inputs
    df_viz = pd.read_parquet(data_dir / "df_viz_final_cache.parquet")
    df_assignments = pd.read_csv(data_dir / "journal_clusters_member_assignment.csv")
    df_hierarchy = pd.read_parquet(data_dir / "topic_dendrogram.parquet")
    df_profiles = pd.read_parquet(data_dir / "embo_author_profiles.parquet")

    # --- Subfield enrichment ---
    print("\n[Subfield enrichment]")
    # df_viz uses "dominant_subfield"; assignment CSV uses "subfield" (from profiles)
    # Rename so both use the same column name for the enrichment function
    df_assignments_sf = df_assignments.copy()
    if "subfield" in df_assignments_sf.columns and "dominant_subfield" not in df_assignments_sf.columns:
        df_assignments_sf["dominant_subfield"] = df_assignments_sf["subfield"]

    df_enrichment = subfield_enrichment(
        df_background=df_viz,
        df_profiles=df_assignments_sf,
        subfield_col="dominant_subfield",
    )
    print(df_enrichment.sort_values("fold_enrichment", ascending=False).head(10).to_string(index=False))

    plot_observed_vs_expected(
        df_enrichment,
        title="Subfield distribution: Members & Candidates vs Background",
        out_path=plots_dir / "enrichment_subfield_observed_vs_expected.html",
    )
    plot_fold_enrichment(
        df_enrichment,
        title="Subfield fold enrichment: Members & Candidates vs Background",
        out_path=plots_dir / "enrichment_subfield_fold.html",
    )

    # --- Journal cluster enrichment (L1, L2, L3) using lib.journal_enrichment ---
    print("\n[Journal cluster enrichment]")

    # Build preprint_assignments: background authors treated as "preprints" baseline
    # In the real pipeline this was actual BioRxiv preprints; here we use the
    # 50k background last authors as the baseline population
    preprint_assignments = df_viz[["author_id", "dominant_subfield"]].copy()
    # Attach hierarchy to background via journal assignment
    bg_journal_assignment = pd.read_csv(data_dir / "journal_clusters_member_assignment.csv")

    # Use df_assignments directly as member_assignment (it has source_type)
    member_assignment = df_assignments[df_assignments["source_type"].isin(["member", "candidate"])].copy()

    for level in ["L1", "L2", "L3"]:
        if f"cluster_names_{level}" not in member_assignment.columns:
            print(f"  Skipping {level} (column missing)")
            continue
        try:
            df_enr = run_enrichment(
                preprint_assignments=bg_journal_assignment,
                member_assignment=member_assignment,
                level=level,
            )
            plot_cluster_enrichment(df_enr, level, plots_dir)
        except Exception as e:
            print(f"  Warning: enrichment failed for {level}: {e}")

    print("Step 4 complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrichment analysis")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
