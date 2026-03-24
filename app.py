import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import io
from utils import intensity_utils

st.set_page_config(layout="wide", page_title="Intensity Viewer")
st.title("Interactive Intensity Expression Viewer")
st.markdown("Select genes and stages to explore normalized intensity profiles.")

# ==============================================================================
# DATA STRUCTURE
# ==============================================================================
BASE_STAGES = ["3.3", "4.1", "4.2", "4.3", "5.1", "5.2", "5.3", "6.1", "6.2"]

@st.cache_data
def load_embryo_cached(tiff_path):
    return intensity_utils.load_embryo(tiff_path)

# ==============================================================================
# SIDEBAR: SELECT STAGE
# ==============================================================================
st.sidebar.title("Select Stage")

# Collect all (gene_folder, stage) combos the user can pick
col1, col2 = st.sidebar.columns(2)
stage_selection = []
for idx, stage in enumerate(BASE_STAGES):
    col = col1 if idx % 2 == 0 else col2
    with col:
        if st.checkbox(f"Stage {stage}", value=False, key=f"chk_{stage}"):
            stage_selection.append(stage)

data_source_options = []
for stage in stage_selection:
    folder_path = os.path.join("data", stage)
    if not os.path.isdir(folder_path):
        continue
    embryos = sorted([
        os.path.basename(f).replace(".tif", "")
        for f in glob.glob(os.path.join(folder_path, "EMB_*.tif"))
    ])
    for emb in embryos:
        data_source_options.append(f"Stage {stage} ({emb})")

selected_sources = st.sidebar.multiselect(
    "Select embryos to visualize",
    options=data_source_options,
    default=data_source_options
)

# Parse selections into: [(gene_folder, stage, embryo_name), ...]
parsed_sources = []
for item in selected_sources:
    left, emb_part = item.split(" (")
    emb_name = emb_part.rstrip(")")
    stage = left.replace("Stage ", "").strip()
    parsed_sources.append((stage, emb_name.strip()))

# ==============================================================================
# SIDEBAR: SELECT GENES
# ==============================================================================
st.sidebar.title("Select Genes")
selected_genes = []
col1, col2 = st.sidebar.columns(2)
for idx, gene in enumerate(intensity_utils.GENE_ORDER):
    col = col1 if idx % 2 == 0 else col2
    with col:
        if st.checkbox(gene, value=False, key=f"gene_{gene}"):
            selected_genes.append(gene)

# ==============================================================================
# SIDEBAR: STAGE DISPLAY OPTIONS
# ==============================================================================
st.sidebar.title("Stage Display Options")
smooth_stage = st.sidebar.checkbox("Smooth profiles", value=False, key="smooth_stage")
smooth_frac  = st.sidebar.number_input(
    "Smoothing fraction", min_value=0.05, max_value=0.5,
    value=0.1, step=0.05, disabled=not smooth_stage
)
smooth_order = st.sidebar.number_input(
    "Polynomial order", min_value=2, max_value=5,
    value=3, step=1, disabled=not smooth_stage
)

# ==============================================================================
# INTENSITIES PLOT
# ==============================================================================
if not parsed_sources:
    st.info("Select one or more stages and embryos from the sidebar.")
elif not selected_genes:
    st.info("Select one or more genes from the sidebar.")
else:
    fig, ax = plt.subplots(figsize=(18, 6))

    for (stage, embryo_name) in parsed_sources:
        tiff_path = os.path.join("data", stage, f"{embryo_name}.tif")
        if not os.path.exists(tiff_path):
            st.warning(f"File not found: {tiff_path}")
            continue

        embryo_data = load_embryo_cached(tiff_path)

        for gene in selected_genes:
            gdata = embryo_data.get(gene)
            if gdata is None:
                continue

            x = gdata["x"]
            y = gdata["y"]

            if smooth_stage:
                y = intensity_utils.smooth_signal(
                    y, frac=smooth_frac, polyorder=int(smooth_order)
                )
                y = np.clip(y, 0, 1)

            color  = intensity_utils.COLORS.get(gene, "black")
            suffix = " (smoothed)" if smooth_stage else ""
            label  = f"{gene} - Stage {stage} {embryo_name}{suffix}"
            ax.plot(x, y, lw=2, color=color, label=label)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.2)
    ax.set_xlabel("Normalized position (0–1)")
    ax.set_ylabel("Normalized intensity (0–1)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    st.pyplot(fig)

    buf_png = io.BytesIO()
    fig.savefig(buf_png, format="png", dpi=150, bbox_inches="tight")
    buf_png.seek(0)
    st.download_button("Download PNG", buf_png,
                       file_name="intensity_plot.png", mime="image/png")

    buf_pdf = io.BytesIO()
    fig.savefig(buf_pdf, format="pdf", bbox_inches="tight")
    buf_pdf.seek(0)
    st.download_button("Download PDF", buf_pdf,
                       file_name="intensity_plot.pdf", mime="application/pdf")
    plt.close(fig)