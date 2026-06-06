"""
BOM Space Explorer — Terralytiq Pilot
======================================
Self-contained Streamlit app. Reads pre-computed parquet + JSON
produced by generate_data.py.

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BOM Space Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Password gate ──────────────────────────────────────────────────────────────
def check_password() -> bool:
    """Show a login form and return True once the correct password is entered."""

    def _password_entered():
        if st.session_state["_password_input"] == st.secrets.get("password", ""):
            st.session_state["password_correct"] = True
            del st.session_state["_password_input"]
        else:
            st.session_state["password_correct"] = False

    if st.session_state.get("password_correct"):
        return True

    st.markdown("## 🔬 BOM Space Explorer")
    st.caption("Terralytiq Pilot — Component Cluster Analysis")
    st.text_input(
        "Password",
        type="password",
        placeholder="Enter the access password",
        on_change=_password_entered,
        key="_password_input",
    )
    if st.session_state.get("password_correct") is False:
        st.error("Incorrect password. Please try again.")
    return False


if not check_password():
    st.stop()

# ── Paths ──────────────────────────────────────────────────────────────────────
HERE      = Path(__file__).parent
DATA_FILE = HERE / "data" / "bom_clusters.parquet"
PROF_FILE = HERE / "data" / "cluster_profiles.json"

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_parquet(DATA_FILE)
    with open(PROF_FILE, "r", encoding="utf-8") as f:
        profiles = json.load(f)
    return df, profiles


if not DATA_FILE.exists():
    st.error(
        "**Data file not found.**  \n"
        "Run `python generate_data.py` from the `cluster_explorer/` folder first."
    )
    st.stop()

df, profiles = load_data()

# ── Color palettes ─────────────────────────────────────────────────────────────
# 30 distinct colors (matplotlib tab20 + tab20b) for up to 30 clusters
CLUSTER_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#7f7f7f",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#c7c7c7",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#5254a3", "#8ca252", "#bd9e39", "#d6616b", "#ce6dbd",
]
NOISE_COLOR = "rgba(160,160,160,0.22)"

# 27 product categories → distinct palette
CATEGORY_LIST = [
    "assay_or_test_kit",        "cell_culture_reagent",    "plastic_consumable",
    "extraction_or_purification_kit", "enzyme_or_master_mix", "flow_cytometry_reagent",
    "chemical_reagent",         "protein_or_antibody",     "nucleic_acid_or_oligo",
    "buffer_or_solution",       "small_molecule_inhibitor","stain_or_dye",
    "growth_factor_or_cytokine","antibiotic_or_antimicrobial","gel_or_electrophoresis",
    "filter_or_membrane",       "culture_media_or_agar",   "chromatography",
    "device_or_equipment",      "sealing_film",            "ppe_or_safety",
    "packaging_or_paper",       "absorbent_or_textile",    "waste_or_disposal",
    "gas_or_cylinder",          "diagnostic_test_strip",   "other",
]
CAT_COLORS_RAW = [
    "#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f","#edc948","#b07aa1",
    "#ff9da7","#9c755f","#bab0ac","#1b9e77","#d95f02","#7570b3","#e7298a",
    "#66a61e","#e6ab02","#a6761d","#666666","#a6cee3","#1f78b4","#b2df8a",
    "#33a02c","#fb9a99","#e31a1c","#fdbf6f","#ff7f00","#aaaaaa",
]
CAT_COLOR = {cat: CAT_COLORS_RAW[i % len(CAT_COLORS_RAW)]
             for i, cat in enumerate(CATEGORY_LIST)}

# ── Pre-compute helper maps ────────────────────────────────────────────────────
cluster_ids   = sorted(c for c in df["cluster"].unique() if c != -1)
cluster_sizes = df[df["cluster"] != -1].groupby("cluster").size()
n_total       = len(df)
n_noise       = int((df["cluster"] == -1).sum())
n_clusters    = len(cluster_ids)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 BOM Space Explorer")
    st.caption("Terralytiq Pilot — Component Cluster Analysis")
    st.divider()

    view_mode = st.radio(
        "**View Mode**",
        ["BOM Clusters", "Product Category"],
        index=0,
        help=(
            "**BOM Clusters** — colour by HDBSCAN cluster (material composition)\n\n"
            "**Product Category** — colour by product type (keyword-labelled)"
        ),
    )

    dim_mode = st.radio("**Dimensions**", ["2D", "3D"], index=1, horizontal=True)

    st.divider()

    nav_opts = ["— All Clusters —"] + [
        f"Cluster {c}  ({cluster_sizes.get(c, 0)} items)"
        for c in cluster_ids
    ]
    nav = st.selectbox("**Navigate to Cluster**", nav_opts, index=0)
    selected_cid: int | None = (
        None if nav == "— All Clusters —" else int(nav.split()[1])
    )

    st.divider()

    show_noise  = st.checkbox("Show noise points", value=True)
    show_labels = st.checkbox("Show cluster labels", value=True)

    st.divider()

    # Dataset overview
    st.markdown("**Dataset Overview**")
    col_a, col_b = st.columns(2)
    col_a.metric("Components", f"{n_total:,}")
    col_b.metric("Clusters",   n_clusters)
    col_a.metric("Noise",      f"{n_noise:,}")
    col_b.metric("Clustered",  f"{100*(1-n_noise/n_total):.0f}%")

    st.divider()
    if view_mode == "Product Category":
        cats_present = df["product_category"].value_counts()
        st.markdown("**Category counts**")
        for cat, cnt in cats_present.head(8).items():
            label = cat.replace("_", " ")
            st.markdown(
                f"<span style='font-size:11px;color:{CAT_COLOR.get(cat,'#888')};'>■</span> "
                f"<span style='font-size:11px;'>{label}: **{cnt}**</span>",
                unsafe_allow_html=True,
            )

# ── Filter ─────────────────────────────────────────────────────────────────────
plot_df = df if show_noise else df[df["cluster"] != -1].copy()

# ── Hover text builder ─────────────────────────────────────────────────────────
def make_hover(sub: pd.DataFrame) -> pd.Series:
    name    = sub["component_name"].fillna("").str[:65]
    cid_col = sub["component_id"].astype(str)
    sup     = sub["supplier"].fillna("")
    cat     = sub["product_category"].fillna("").str.replace("_", " ")
    pcf     = sub["pcf_per_unit"].apply(
        lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
    )
    spend   = sub["spend_per_unit"].apply(
        lambda x: f"€{x:,.2f}" if pd.notna(x) else "N/A"
    )
    wt      = sub["total_weight_kg"].apply(
        lambda x: f"{x:.3f} kg" if pd.notna(x) else "N/A"
    )
    cl      = sub["cluster"].astype(str)
    rz      = sub["residual_zscore"].apply(
        lambda x: f"{x:+.2f}σ" if pd.notna(x) else ""
    )
    hi      = sub["is_high_carbon"].astype(str).replace({"1": " ⚠ HIGH", "0": ""})
    mats    = sub["top_materials"].fillna("")

    return (
        "<b>" + name + "</b>"
        + "<br>ID: " + cid_col
        + "<br>Supplier: " + sup
        + "<br>Category: " + cat
        + "<br>PCF: " + pcf + " kgCO₂e/unit" + hi
        + "<br>Residual: " + rz
        + "<br>Spend/unit: " + spend
        + "<br>Weight: " + wt
        + "<br>Cluster: " + cl
        + "<br><i>" + mats + "</i>"
    )

# ── Zoom bounds ────────────────────────────────────────────────────────────────
def _bounds_2d(cid: int, pad: float = 0.18, min_pad: float = 4.0):
    m  = df["cluster"] == cid
    xs = df.loc[m, "tsne2d_x"]
    ys = df.loc[m, "tsne2d_y"]
    px = max((xs.max() - xs.min()) * pad, min_pad)
    py = max((ys.max() - ys.min()) * pad, min_pad)
    return [xs.min() - px, xs.max() + px], [ys.min() - py, ys.max() + py]


def _bounds_3d(cid: int, pad: float = 0.22, min_pad: float = 4.0):
    m = df["cluster"] == cid
    result = {}
    for ax in ("x", "y", "z"):
        v = df.loc[m, f"tsne3d_{ax}"]
        p = max((v.max() - v.min()) * pad, min_pad)
        result[ax] = [v.min() - p, v.max() + p]
    return result

# ── Build Plotly figure ────────────────────────────────────────────────────────
fig = go.Figure()

if view_mode == "BOM Clusters":
    # noise first so clusters render on top
    ordered_groups = ([-1] if show_noise and -1 in plot_df["cluster"].values else []) + cluster_ids

    for lbl in ordered_groups:
        mask    = plot_df["cluster"] == lbl
        sub     = plot_df[mask]
        is_noise = (lbl == -1)

        color   = NOISE_COLOR if is_noise else CLUSTER_COLORS[lbl % len(CLUSTER_COLORS)]
        name    = "Noise" if is_noise else f"C{lbl} ({cluster_sizes.get(lbl, 0)})"
        opacity = 0.18 if is_noise else 0.78
        s2, s3  = (3, 2) if is_noise else (6, 4)

        hover = make_hover(sub)

        if dim_mode == "2D":
            fig.add_trace(go.Scattergl(
                x=sub["tsne2d_x"].values,
                y=sub["tsne2d_y"].values,
                mode="markers",
                name=name,
                text=hover.values,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=s2, color=color, opacity=opacity, line=dict(width=0)),
                legendgroup=str(lbl),
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=sub["tsne3d_x"].values,
                y=sub["tsne3d_y"].values,
                z=sub["tsne3d_z"].values,
                mode="markers",
                name=name,
                text=hover.values,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=s3, color=color, opacity=opacity, line=dict(width=0)),
                legendgroup=str(lbl),
            ))

    # centroid labels
    if show_labels:
        for lbl in cluster_ids:
            m = df["cluster"] == lbl
            if dim_mode == "2D":
                cx = float(df.loc[m, "tsne2d_x"].mean())
                cy = float(df.loc[m, "tsne2d_y"].mean())
                fig.add_annotation(
                    x=cx, y=cy, text=str(lbl), showarrow=False,
                    font=dict(size=9, color="black", family="Arial Black"),
                    bgcolor="white",
                    bordercolor="rgba(80,80,80,0.55)",
                    borderwidth=1,
                    opacity=0.9,
                )
            else:
                cx = float(df.loc[m, "tsne3d_x"].mean())
                cy = float(df.loc[m, "tsne3d_y"].mean())
                cz = float(df.loc[m, "tsne3d_z"].mean())
                fig.add_trace(go.Scatter3d(
                    x=[cx], y=[cy], z=[cz],
                    mode="text",
                    text=[str(lbl)],
                    textfont=dict(size=11, color="black"),
                    showlegend=False,
                    hoverinfo="skip",
                ))

else:  # Product Category view
    cats_in_data = [c for c in CATEGORY_LIST if c in plot_df["product_category"].values]
    for cat in cats_in_data:
        mask = plot_df["product_category"] == cat
        sub  = plot_df[mask]
        color = CAT_COLOR.get(cat, "#888888")
        label = cat.replace("_", " ")
        name  = f"{label} ({mask.sum()})"
        hover = make_hover(sub)

        if dim_mode == "2D":
            fig.add_trace(go.Scattergl(
                x=sub["tsne2d_x"].values,
                y=sub["tsne2d_y"].values,
                mode="markers",
                name=name,
                text=hover.values,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=6, color=color, opacity=0.75, line=dict(width=0)),
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=sub["tsne3d_x"].values,
                y=sub["tsne3d_y"].values,
                z=sub["tsne3d_z"].values,
                mode="markers",
                name=name,
                text=hover.values,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=4, color=color, opacity=0.72, line=dict(width=0)),
            ))

# ── Layout ─────────────────────────────────────────────────────────────────────
common_layout = dict(
    height=700,
    margin=dict(l=0, r=0, b=10, t=45),
    hovermode="closest",
    legend=dict(
        font=dict(size=9),
        itemsizing="constant",
        orientation="v",
        x=1.01,
        y=0.98,
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(0,0,0,0.1)",
        borderwidth=1,
    ),
    paper_bgcolor="white",
    title=dict(
        text=(
            f"BOM Material Space — t-SNE {dim_mode} | "
            + ("HDBSCAN Clusters" if view_mode == "BOM Clusters" else "Product Categories")
            + (f"  ·  Cluster {selected_cid}" if selected_cid is not None else "")
        ),
        font=dict(size=15),
        x=0.5,
        xanchor="center",
    ),
)

if dim_mode == "2D":
    xaxis_cfg = dict(
        title="t-SNE 1",
        showgrid=True,
        gridcolor="rgba(200,200,215,0.45)",
        zeroline=False,
    )
    yaxis_cfg = dict(
        title="t-SNE 2",
        showgrid=True,
        gridcolor="rgba(200,200,215,0.45)",
        zeroline=False,
    )
    if selected_cid is not None:
        xr, yr = _bounds_2d(selected_cid)
        xaxis_cfg["range"] = xr
        yaxis_cfg["range"] = yr

    fig.update_layout(
        **common_layout,
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
        plot_bgcolor="rgba(245,246,250,1)",
    )
else:
    ax_cfg = dict(
        showgrid=True,
        gridcolor="rgba(200,200,215,0.5)",
        showbackground=True,
        backgroundcolor="rgba(245,246,250,0.7)",
    )
    scene = dict(
        xaxis=dict(title="t-SNE 1", **ax_cfg),
        yaxis=dict(title="t-SNE 2", **ax_cfg),
        zaxis=dict(title="t-SNE 3", **ax_cfg),
    )
    if selected_cid is not None:
        b = _bounds_3d(selected_cid)
        scene["xaxis"]["range"] = b["x"]
        scene["yaxis"]["range"] = b["y"]
        scene["zaxis"]["range"] = b["z"]

    fig.update_layout(**common_layout, scene=scene)

# ── Main content ───────────────────────────────────────────────────────────────
st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"bom_space_{dim_mode.lower()}_{view_mode.lower().replace(' ','_')}",
            "scale": 2,
        },
    },
)

# ── Cluster detail panel ────────────────────────────────────────────────────────
if selected_cid is not None:
    st.divider()
    prof     = profiles.get(str(selected_cid), {})
    cdf      = df[df["cluster"] == selected_cid]
    n_in     = len(cdf)
    n_hi     = int(prof.get("n_high_carbon", 0))
    n_lo     = int(prof.get("n_low_carbon", 0))

    st.subheader(f"Cluster {selected_cid} — {n_in} components")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Components",       n_in)
    m2.metric("PCF mean (unit)",  f"{prof.get('pcf_mean', 0):.3f} kgCO₂e")
    m3.metric("PCF median",       f"{prof.get('pcf_median', 0):.3f} kgCO₂e")
    m4.metric("PCF range",        f"{prof.get('pcf_min', 0):.2f} – {prof.get('pcf_max', 0):.2f}")
    m5.metric("⚠ High carbon",    n_hi, delta=f"{100*n_hi/n_in:.0f}%", delta_color="inverse")
    m6.metric("✓ Best-in-class",  n_lo, delta=f"{100*n_lo/n_in:.0f}%", delta_color="normal")

    col_l, col_r = st.columns(2)

    # Materials
    with col_l:
        st.markdown("**Mean material share in cluster (BOM %)**")
        top_mats = prof.get("top_materials", {})
        if top_mats:
            sorted_mats = sorted(top_mats.items(), key=lambda x: x[1], reverse=True)
            mat_df = pd.DataFrame(sorted_mats, columns=["material", "mean_%"])
            bar_fig = go.Figure(go.Bar(
                x=mat_df["mean_%"],
                y=mat_df["material"],
                orientation="h",
                marker_color="#4e79a7",
                text=mat_df["mean_%"].apply(lambda v: f"{v:.1f}%"),
                textposition="outside",
            ))
            bar_fig.update_layout(
                height=max(220, len(sorted_mats) * 30 + 40),
                margin=dict(l=0, r=30, t=10, b=10),
                xaxis_title="Mean % in cluster",
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="white",
            )
            st.plotly_chart(bar_fig, use_container_width=True)
        else:
            st.info("No dominant materials above threshold.")

    # Product categories
    with col_r:
        st.markdown("**Product categories in cluster**")
        cat_vc = cdf["product_category"].value_counts()
        pie_fig = go.Figure(go.Pie(
            labels=[l.replace("_", " ") for l in cat_vc.index],
            values=cat_vc.values,
            hole=0.38,
            marker=dict(colors=[CAT_COLOR.get(c, "#aaa") for c in cat_vc.index]),
            textinfo="label+percent",
            textfont=dict(size=9),
            insidetextorientation="radial",
        ))
        pie_fig.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=10),
            showlegend=False,
            paper_bgcolor="white",
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    # Top components table
    st.markdown("**Top 15 components by PCF (kgCO₂e/unit)**")
    tbl = (
        cdf[["component_name", "component_id", "supplier",
             "pcf_per_unit", "total_weight_kg", "spend_per_unit",
             "product_category", "residual_zscore",
             "is_high_carbon", "top_materials"]]
        .nlargest(15, "pcf_per_unit")
        .copy()
    )
    tbl["is_high_carbon"] = tbl["is_high_carbon"].map({1: "⚠ YES", 0: ""})
    tbl["residual_zscore"] = tbl["residual_zscore"].apply(lambda x: f"{x:+.2f}σ" if pd.notna(x) else "")
    tbl["product_category"] = tbl["product_category"].str.replace("_", " ")
    tbl = tbl.rename(columns={
        "component_name":   "Name",
        "component_id":     "ID",
        "supplier":         "Supplier",
        "pcf_per_unit":     "PCF (kgCO₂e/unit)",
        "total_weight_kg":  "Weight (kg)",
        "spend_per_unit":   "Spend/unit (€)",
        "product_category": "Category",
        "residual_zscore":  "Residual z",
        "is_high_carbon":   "High Carbon",
        "top_materials":    "Top Materials",
    })
    st.dataframe(
        tbl.set_index("ID"),
        use_container_width=True,
        hide_index=False,
        column_config={
            "PCF (kgCO₂e/unit)": st.column_config.NumberColumn(format="%.3f"),
            "Weight (kg)":        st.column_config.NumberColumn(format="%.3f"),
            "Spend/unit (€)":     st.column_config.NumberColumn(format="€%.2f"),
        },
    )

else:
    # Global overview when no cluster is selected
    st.divider()
    st.subheader("Global Overview")

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Total components",   f"{n_total:,}")
    g2.metric("HDBSCAN clusters",   n_clusters)
    g3.metric("Noise points",       f"{n_noise:,} ({100*n_noise/n_total:.0f}%)")
    g4.metric("⚠ High-carbon flagged",
              int(df["is_high_carbon"].sum()),
              delta=f"{100*df['is_high_carbon'].mean():.1f}%",
              delta_color="inverse")

    left, right = st.columns(2)

    with left:
        st.markdown("**Cluster sizes (top 20)**")
        sz = cluster_sizes.sort_values(ascending=False).head(20)
        size_fig = go.Figure(go.Bar(
            x=[f"C{c}" for c in sz.index],
            y=sz.values,
            marker_color=[CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in sz.index],
            text=sz.values,
            textposition="outside",
        ))
        size_fig.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=10),
            yaxis_title="# components",
            xaxis_title="cluster",
            paper_bgcolor="white",
            plot_bgcolor="rgba(245,246,250,1)",
        )
        st.plotly_chart(size_fig, use_container_width=True)

    with right:
        st.markdown("**Product category distribution**")
        cat_vc = df[df["product_category"] != "other"]["product_category"].value_counts().head(15)
        cat_fig = go.Figure(go.Bar(
            x=cat_vc.values,
            y=[l.replace("_", " ") for l in cat_vc.index],
            orientation="h",
            marker_color=[CAT_COLOR.get(c, "#888") for c in cat_vc.index],
            text=cat_vc.values,
            textposition="outside",
        ))
        cat_fig.update_layout(
            height=380,
            margin=dict(l=0, r=30, t=10, b=10),
            xaxis_title="# components",
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="white",
        )
        st.plotly_chart(cat_fig, use_container_width=True)
