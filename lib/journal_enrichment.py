"""
Per-unit enrichment: members and candidates vs preprints (baseline).
Preprints define unit sizes. Fisher exact (greater), fold = (obs/total_group)/(preprints_in_unit/total_preprints),
FDR BH. Supports levels: L1, L2, L3 (cluster), or "journal" (single journal).
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests


def _normalize_journal(s: str) -> str:
    """Normalize journal name for matching (lowercase, strip)."""
    if not isinstance(s, str) or pd.isna(s):
        return ""
    return s.strip().lower()


def run_enrichment(
    preprint_assignments: pd.DataFrame,
    member_assignment: pd.DataFrame,
    level: str = "L3",
) -> pd.DataFrame:
    """
    Run enrichment of members and candidates vs preprints at the given level.

    Parameters
    ----------
    preprint_assignments : DataFrame
        Must have: assigned_journal, and for cluster levels cluster_id_L1/L2/L3, cluster_names_L1/L2/L3,
        and assigned_journal_norm for journal level.
    member_assignment : DataFrame
        Must have: source_type ('member' | 'candidate'), cluster_id (L3). For L1/L2 must also have
        cluster_id_L1, cluster_names_L1, cluster_id_L2, cluster_names_L2 (add upstream via preprint mapping).
        For journal level: top_1_journal.
    level : str
        One of "L1", "L2", "L3", "journal". L1/L2/L2 = cluster level; "journal" = single journal.

    Returns
    -------
    DataFrame with columns:
        unit_id, unit_name, preprints_in_unit,
        obs_members, expected_members, fold_member, p_member, p_adj_member, significance_member,
        obs_candidates, expected_candidates, fold_candidate, p_candidate, p_adj_candidate, significance_candidate,
        level (str).
    """
    assigned = preprint_assignments[
        (preprint_assignments["assigned_journal"] != "Below Threshold")
    ].copy()

    members = member_assignment[member_assignment["source_type"] == "member"]
    candidates = member_assignment[member_assignment["source_type"] == "candidate"]
    total_members = len(members)
    total_candidates = len(candidates)

    if level.upper() == "L1":
        id_col = "cluster_id_L1"
        name_col = "cluster_names_L1"
        assigned = assigned.dropna(subset=[id_col])
        assigned[id_col] = assigned[id_col].astype(int)
        assigned["unit_id"] = assigned[id_col]
        assigned["unit_name"] = assigned[name_col]
        # Use L1 columns from member_assignment (must be added upstream)
        mem = members.dropna(subset=[id_col]).copy()
        mem["unit_id"] = mem[id_col].astype(int)
        mem["unit_name"] = mem[name_col]
        cand = candidates.dropna(subset=[id_col]).copy()
        cand["unit_id"] = cand[id_col].astype(int)
        cand["unit_name"] = cand[name_col]
        unit_id_col = "unit_id"
        unit_name_col = "unit_name"
    elif level.upper() == "L2":
        id_col = "cluster_id_L2"
        name_col = "cluster_names_L2"
        assigned = assigned.dropna(subset=[id_col])
        assigned[id_col] = assigned[id_col].astype(int)
        assigned["unit_id"] = assigned[id_col]
        assigned["unit_name"] = assigned[name_col]
        mem = members.dropna(subset=[id_col]).copy()
        mem["unit_id"] = mem[id_col].astype(int)
        mem["unit_name"] = mem[name_col]
        cand = candidates.dropna(subset=[id_col]).copy()
        cand["unit_id"] = cand[id_col].astype(int)
        cand["unit_name"] = cand[name_col]
        unit_id_col = "unit_id"
        unit_name_col = "unit_name"
    elif level.upper() == "L3":
        id_col = "cluster_id_L3"
        name_col = "cluster_names_L3"
        assigned = assigned.dropna(subset=[id_col])
        assigned["unit_id"] = assigned[id_col].astype(int)
        assigned["unit_name"] = assigned[name_col]
        mem = members.copy()
        cand = candidates.copy()
        # CSV may have cluster_id_L3/cluster_names_L3 or legacy cluster_id/cluster_names
        mid = id_col if id_col in mem.columns else "cluster_id"
        mname = name_col if name_col in mem.columns else "cluster_names"
        mem["unit_id"] = mem[mid].astype(int)
        mem["unit_name"] = mem[mname]
        cand["unit_id"] = cand[mid].astype(int)
        cand["unit_name"] = cand[mname]
        unit_id_col = "unit_id"
        unit_name_col = "unit_name"
    elif level.lower() == "journal":
        assigned = assigned.dropna(subset=["assigned_journal_norm"])
        assigned["unit_id"] = assigned["assigned_journal_norm"]
        assigned["unit_name"] = assigned["assigned_journal"]
        mem = members.copy()
        mem["unit_id"] = mem["top_1_journal"].apply(_normalize_journal)
        mem["unit_name"] = mem["unit_id"]
        cand = candidates.copy()
        cand["unit_id"] = cand["top_1_journal"].apply(_normalize_journal)
        cand["unit_name"] = cand["unit_id"]
        unit_id_col = "unit_id"
        unit_name_col = "unit_name"
    else:
        raise ValueError(f"level must be one of L1, L2, L3, journal; got {level!r}")

    total_preprints = len(assigned)
    preprint_counts = assigned.groupby(unit_id_col).agg(
        preprints_in_unit=(unit_id_col, "size"),
        unit_name=("unit_name", "first"),
    )
    preprint_counts = preprint_counts.reset_index()
    unit_names = preprint_counts.set_index(unit_id_col)["unit_name"].to_dict()

    member_counts = mem.groupby(unit_id_col).size().reindex(preprint_counts[unit_id_col]).fillna(0).astype(int)
    candidate_counts = cand.groupby(unit_id_col).size().reindex(preprint_counts[unit_id_col]).fillna(0).astype(int)

    rows = []
    for _, row in preprint_counts.iterrows():
        uid = row[unit_id_col]
        preprints_in_unit = int(row["preprints_in_unit"])
        if preprints_in_unit == 0:
            continue
        obs_members = int(member_counts.loc[uid])
        obs_candidates = int(candidate_counts.loc[uid])
        expected_members = total_members * (preprints_in_unit / total_preprints)
        expected_candidates = total_candidates * (preprints_in_unit / total_preprints)
        frac_preprints = preprints_in_unit / total_preprints
        fold_member = (obs_members / total_members) / frac_preprints if frac_preprints else 0.0
        fold_candidate = (obs_candidates / total_candidates) / frac_preprints if frac_preprints else 0.0

        table_member = [
            [obs_members, total_members - obs_members],
            [preprints_in_unit, total_preprints - preprints_in_unit],
        ]
        table_candidate = [
            [obs_candidates, total_candidates - obs_candidates],
            [preprints_in_unit, total_preprints - preprints_in_unit],
        ]
        _, p_member = fisher_exact(table_member, alternative="greater")
        _, p_candidate = fisher_exact(table_candidate, alternative="greater")

        rows.append({
            "unit_id": uid,
            "unit_name": unit_names.get(uid, str(uid)),
            "preprints_in_unit": preprints_in_unit,
            "obs_members": obs_members,
            "expected_members": expected_members,
            "fold_member": fold_member,
            "p_member": p_member,
            "obs_candidates": obs_candidates,
            "expected_candidates": expected_candidates,
            "fold_candidate": fold_candidate,
            "p_candidate": p_candidate,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        df["p_adj_member"] = []
        df["p_adj_candidate"] = []
        df["significance_member"] = []
        df["significance_candidate"] = []
        df["level"] = level
        return df

    _, p_adj_member, _, _ = multipletests(df["p_member"], method="fdr_bh")
    _, p_adj_candidate, _, _ = multipletests(df["p_candidate"], method="fdr_bh")
    df["p_adj_member"] = p_adj_member
    df["p_adj_candidate"] = p_adj_candidate
    # Significant = enriched (fold > 1) and FDR-corrected p < 0.05
    df["significance_member"] = (df["fold_member"] > 1) & (df["p_adj_member"] < 0.05)
    df["significance_candidate"] = (df["fold_candidate"] > 1) & (df["p_adj_candidate"] < 0.05)
    df["level"] = level
    df = df.sort_values("preprints_in_unit", ascending=False).reset_index(drop=True)
    return df


def plot_observed_expected(
    df_enrichment: pd.DataFrame,
    group: str,
    level_label: str | None = None,
    name_col: str = "unit_name",
    obs_col: str | None = None,
    expected_col: str | None = None,
    max_name_len: int = 50,
    height_per_row: int = 22,
    out_html: str | None = None,
):
    """
    Bar plot: observed vs expected per unit for one group (members or candidates).

    Parameters
    ----------
    df_enrichment : DataFrame
        Output of run_enrichment (must have obs_*, expected_* and a name column).
    group : str
        "members" or "candidates".
    level_label : str, optional
        Label for title (e.g. "L3", "journal").
    name_col : str
        Column to use for y-axis labels.
    obs_col, expected_col : str, optional
        Override default obs_members/expected_members or obs_candidates/expected_candidates.
    max_name_len : int
        Truncate names for y-axis.
    height_per_row : int
        Plot height per row.
    out_html : str, optional
        If set, save figure to this path.

    Returns
    -------
    plotly Figure
    """
    import plotly.graph_objects as go

    group = group.lower()
    if group == "members":
        obs_col = obs_col or "obs_members"
        expected_col = expected_col or "expected_members"
        color = "steelblue"
    else:
        obs_col = obs_col or "obs_candidates"
        expected_col = expected_col or "expected_candidates"
        color = "darkorange"

    df = df_enrichment.copy()
    df["_label"] = df[name_col].astype(str).str.slice(0, max_name_len)

    title = f"{group.capitalize()}: observed vs expected per unit"
    if level_label:
        title = f"{title} ({level_label})"

    # Vertical bar chart (normal column chart): categories on x-axis, values on y-axis, orientation="v"
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Observed",
            x=df["_label"],
            y=df[obs_col],
            orientation="v",  # "v" = vertical bars (up); "h" = horizontal bars (sideways)
            marker_color="orange",
            text=df[obs_col],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expected",
            x=df["_label"],
            y=df[expected_col].round(2),
            orientation="v",
            marker_color="lightyellow",
            text=df[expected_col].round(2),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        barmode="group",
        autosize=True,
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(size=11, color="white"),
        margin=dict(l=20, r=80, t=50, b=20),
        xaxis=dict(title="", tickangle=-45, color="white", showgrid=False),
        yaxis=dict(title="Count", color="white", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="white")),
    )
    if out_html:
        fig.write_html(
            out_html,
            full_html=True,
            config=dict(responsive=True),
        )
        # Patch HTML so the plot container fills the browser viewport
        try:
            with open(out_html, encoding="utf-8") as f:
                html = f.read()
            viewport_style = (
                "<style>html,body{margin:0;padding:0;width:100%;height:100%;}"
                ".plotly-graph-div,.js-plotly-plot{width:100%!important;height:100%!important;}</style>"
            )
            if "<head>" in html and viewport_style not in html:
                html = html.replace("<head>", "<head>" + viewport_style, 1)
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(html)
        except Exception:
            pass
    return fig


def plot_fold_enrichment_both(
    df_enrichment: pd.DataFrame,
    level_label: str | None = None,
    name_col: str = "unit_name",
    max_name_len: int = 50,
    out_html: str | None = None,
    journals_by_cluster_id: dict | None = None,
):
    """
    Bar plot: 2 bars per unit — fold enrichment for members and candidates.
    Significant bars: green (members), red (candidates). If journals_by_cluster_id and level_label L1/L2/L3, hover shows journal names (one per line).
    """
    import plotly.graph_objects as go

    df = df_enrichment.copy()
    df["_label"] = df[name_col].astype(str).str.slice(0, max_name_len)
    if level_label and journals_by_cluster_id and level_label in ("L1", "L2", "L3"):
        df["_hover_journals"] = df["unit_id"].map(journals_by_cluster_id.get(level_label, {})).fillna("")
    else:
        df["_hover_journals"] = ""
    hover_j = df["_hover_journals"]

    def _hover_fold(name: str, val):
        if hover_j.astype(str).str.len().gt(0).any():
            return [f"{lb}<br>{name}: {v}<br><br>Journals:<br>{j}" for lb, v, j in zip(df["_label"], val, hover_j)]
        return [f"{lb}<br>{name}: {v}" for lb, v in zip(df["_label"], val)]

    sig_m = df.get("significance_member", pd.Series(False, index=df.index)).astype(bool)
    sig_c = df.get("significance_candidate", pd.Series(False, index=df.index)).astype(bool)
    color_members = ["green" if s else "steelblue" for s in sig_m]
    color_candidates = ["red" if s else "darkorange" for s in sig_c]

    title = "Members & candidates: fold enrichment per unit"
    if level_label:
        title = f"{title} ({level_label})"

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Members (fold)", x=df["_label"], y=df["fold_member"].round(3), marker_color=color_members, text=df["fold_member"].round(3), textposition="outside", hovertext=_hover_fold("Members (fold)", df["fold_member"].round(3)), hoverinfo="text"))
    fig.add_trace(go.Bar(name="Candidates (fold)", x=df["_label"], y=df["fold_candidate"].round(3), marker_color=color_candidates, text=df["fold_candidate"].round(3), textposition="outside", hovertext=_hover_fold("Candidates (fold)", df["fold_candidate"].round(3)), hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="green", symbol="square"), name="Members (significant)", showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="red", symbol="square"), name="Candidates (significant)", showlegend=True))
    fig.update_layout(
        title=title,
        barmode="group",
        autosize=True,
        xaxis=dict(title="", tickangle=-45),
        yaxis=dict(title="Fold enrichment"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if out_html:
        fig.write_html(out_html, full_html=True, config=dict(responsive=True))
        try:
            with open(out_html, encoding="utf-8") as f:
                html = f.read()
            viewport_style = "<style>html,body{margin:0;padding:0;width:100%;height:100%;}.plotly-graph-div,.js-plotly-plot{width:100%!important;height:100%!important;}</style>"
            if "<head>" in html and viewport_style not in html:
                html = html.replace("<head>", "<head>" + viewport_style, 1)
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(html)
        except Exception:
            pass
    return fig


def plot_observed_expected_both(
    df_enrichment: pd.DataFrame,
    level_label: str | None = None,
    name_col: str = "unit_name",
    max_name_len: int = 50,
    height_per_row: int = 22,
    out_html: str | None = None,
    journals_by_cluster_id: dict | None = None,
):
    """
    Bar plot: 4 bars per cluster — observed/expected for members and candidates.
    If journals_by_cluster_id is provided and level_label is L1/L2/L3, hover shows journal names (one per line).

    Parameters
    ----------
    journals_by_cluster_id : dict, optional
        Maps level_label -> { unit_id: "j1<br>j2<br>..." }. Used for hover on L1, L2, L3.
    """
    import plotly.graph_objects as go

    df = df_enrichment.copy()
    df["_label"] = df[name_col].astype(str).str.slice(0, max_name_len)

    if level_label and journals_by_cluster_id and level_label in ("L1", "L2", "L3"):
        df["_hover_journals"] = df["unit_id"].map(journals_by_cluster_id.get(level_label, {})).fillna("")
    else:
        df["_hover_journals"] = ""
    hover_j = df["_hover_journals"]

    def _hover(name: str, val):
        if hover_j.astype(str).str.len().gt(0).any():
            return [f"{lb}<br>{name}: {v}<br><br>Journals:<br>{j}" for lb, v, j in zip(df["_label"], val, hover_j)]
        return [f"{lb}<br>{name}: {v}" for lb, v in zip(df["_label"], val)]

    title = "Members & candidates: observed vs expected per unit"
    if level_label:
        title = f"{title} ({level_label})"

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Members (obs)", x=df["_label"], y=df["obs_members"], marker_color="steelblue", text=df["obs_members"], textposition="outside", hovertext=_hover("Members (obs)", df["obs_members"]), hoverinfo="text"))
    fig.add_trace(go.Bar(name="Members (exp)", x=df["_label"], y=df["expected_members"].round(2), marker_color="lightblue", text=df["expected_members"].round(2), textposition="outside", hovertext=_hover("Members (exp)", df["expected_members"].round(2)), hoverinfo="text"))
    fig.add_trace(go.Bar(name="Candidates (obs)", x=df["_label"], y=df["obs_candidates"], marker_color="darkorange", text=df["obs_candidates"], textposition="outside", hovertext=_hover("Candidates (obs)", df["obs_candidates"]), hoverinfo="text"))
    fig.add_trace(go.Bar(name="Candidates (exp)", x=df["_label"], y=df["expected_candidates"].round(2), marker_color="moccasin", text=df["expected_candidates"].round(2), textposition="outside", hovertext=_hover("Candidates (exp)", df["expected_candidates"].round(2)), hoverinfo="text"))
    fig.update_layout(
        title=title,
        barmode="group",
        autosize=True,
        xaxis=dict(title="", tickangle=-45),
        yaxis=dict(title="Count"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if out_html:
        fig.write_html(out_html, full_html=True, config=dict(responsive=True))
        try:
            with open(out_html, encoding="utf-8") as f:
                html = f.read()
            viewport_style = "<style>html,body{margin:0;padding:0;width:100%;height:100%;}.plotly-graph-div,.js-plotly-plot{width:100%!important;height:100%!important;}</style>"
            if "<head>" in html and viewport_style not in html:
                html = html.replace("<head>", "<head>" + viewport_style, 1)
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(html)
        except Exception:
            pass
    return fig
