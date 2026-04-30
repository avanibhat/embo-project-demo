from numpy import (
    argsort,
    array,
    cos,
    mgrid,
    ndarray,
    pi,
    sin,
)
from plotly.express import colors, imshow
from plotly.graph_objects import (
    Figure,
    Scatter3d,
    Surface,
)
from scipy.cluster.hierarchy import linkage, fcluster
from typing import Any, Dict, List, Tuple


def _cluster(
    M,
    criterion="distance",
    distance_metric="euclidean",  # distance metric. Anything from scipy.spatial.distance can be used
    linkage_method="ward",  # linkage method. Anything from scipy.cluster.hierarchy can be used
    threshold=0,
):
    # rows are samples, columns are features
    lnk = linkage(M, metric=distance_metric, method=linkage_method)
    clusters = fcluster(lnk, t=threshold, criterion=criterion)
    idx = argsort(clusters)
    return lnk, idx

def _cluster_heatmap(
    C: ndarray,
    column_labels: List[str],
    row_labels: List[str],
    **cluster_kwargs,
) -> Tuple[ndarray, List[str], List[str]]:
    _, idx_on_rows = _cluster(C, **cluster_kwargs) # cluster rows
    _, idx_on_cols  = _cluster(C.T, **cluster_kwargs) # cluster columns
    clustered = C[idx_on_rows, :][:, idx_on_cols]
    sorted_row_labels = array(row_labels)[idx_on_rows]
    sorted_col_labels = array(column_labels)[idx_on_cols]
    return clustered, sorted_row_labels.tolist(), sorted_col_labels.tolist(), idx_on_rows, idx_on_cols


def heatmap(
    data: ndarray,
    column_labels: List[str],
    row_labels: List[str],
    cluster_options: Dict[str, Any],
    figure_options: Dict[str, Any],
    layout_options: Dict[str, Any],
    xaxes_options: Dict[str, Any],
    yaxes_options: Dict[str, Any],
):
    cluster, sorted_rows, sorted_columns, _, _ = _cluster_heatmap(
        data,
        column_labels,
        row_labels,
        **cluster_options,
    )
    fig = imshow(
        cluster,
        x=sorted_columns,
        y=sorted_rows,
        **figure_options,
    )
    fig.update_layout(**layout_options)
    fig.update_xaxes(**xaxes_options)
    fig.update_yaxes(**yaxes_options)
    return fig


def spherical(
    x_y_z,
    df,
    custom_data_keys,
    color_key,
    colorscale=colors.sequential.RdBu,  # Turbo
    distance = 1.3,
    showlegend=False,
    name="Spherical Map",
    hovertemplate=None,
):
    figure = Figure()
    marker_color_series = df[color_key]
    # turn the categories into indices of the colorscale
    unique_categories = marker_color_series.unique()
    category_to_color_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
    marker_color = marker_color_series.map(category_to_color_idx)
    # 3D scatter plot
    scatter_trace = Scatter3d(
        x=x_y_z[:, 0],
        y=x_y_z[:, 1],
        z=x_y_z[:, 2],
        mode="markers",
        marker=dict(
            size=7,
            color=marker_color,
            colorscale=colorscale,
            opacity=1,
            symbol="circle",
        ),
        customdata=df[custom_data_keys],
        hovertemplate=hovertemplate,
        name=name,
    )
    figure.add_trace(scatter_trace)

    def ms(x=0., y=0., z=0., radius=1., resolution=100):
        """Return the coordinates for plotting a sphere centered at (x,y,z)"""
        u, v = mgrid[0:2*pi:resolution*2j, 0:pi:resolution*1j]
        X = radius * cos(u)*sin(v) + x
        Y = radius * sin(u)*sin(v) + y
        Z = radius * cos(v) + z
        return {"x":X, "y":Y, "z":Z}

    surface = ms(radius=0.98)
    sphere = Surface(
        **surface,
        opacity=1.0,
        colorscale=[[0,"rgb(200, 220, 255)"], [1,"white"]],
        showscale=False,
        lighting=dict(
            ambient=1.0,
            diffuse=0.9,
        ),
        lightposition=dict(
            x=0,
            y=0,
            z=0,
        ),
        # inactivate hover all together
        hoverinfo="skip",
    )
    figure.add_trace(sphere)

    starting_location = x_y_z[-1]
    figure.update_layout(
        # width=700,
        # height=700,
        # autosize=True,
        showlegend=showlegend,
        # style the legend
        legend=dict(
            x=0.8, xanchor="left",
            y=0.5, yanchor="middle",
            bgcolor="rgba(0, 0, 0, 0.1)",
            font=dict(
                size=14,
                family="Noto sans",
                color="black",
            )
        ),
        coloraxis_showscale=False,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(
                eye=dict(
                    x=starting_location[0]*distance,
                    y=starting_location[1]*distance,
                    z=starting_location[2]*distance
                ),
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
            ),
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=14,
        ),
        margin=dict(
            l=10, r=10, t=10, b=10,
        ),
        template="plotly_white",
    )
    
    return figure