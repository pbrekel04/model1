import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Scenario Modeller", page_icon="🧭", layout="wide")

DEFAULT_FILE = "Arctic_Council_Scorecard_v0.2_Scenario_Modeller.xlsx"

CORE_DIMS = ["SEC","CLIM","PEOP","ECON","SHIP","SCI","GOV","FIN"]
EXT_DIMS  = ["SUBSEA","ALLY","INFRA","HYBRID"]

@st.cache_data(show_spinner=False)
def load_workbook(file_bytes: bytes):
    # Read key sheets
    scorecard = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Scorecard", engine="openpyxl")
    scen_w = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Scenario_Weights", engine="openpyxl")
    return scorecard, scen_w

def coerce_numeric(df: pd.DataFrame, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def get_scenario_weights(scen_w: pd.DataFrame, scenario: str, dims: list[str]) -> dict:
    # Expect Scenario_Weights columns: Scenario, <dims...>
    row = scen_w[scen_w["Scenario"].astype(str).str.strip() == scenario]
    if row.empty:
        return {d: 1/len(dims) for d in dims}
    row = row.iloc[0]
    w = {}
    for d in dims:
        if d in scen_w.columns:
            w[d] = float(row[d])
        else:
            w[d] = 0.0
    return w

def normalise_weights(w: dict) -> dict:
    vals = np.array(list(w.values()), dtype=float)
    vals = np.nan_to_num(vals, nan=0.0)
    s = float(vals.sum())
    if s <= 0:
        return {k: 0.0 for k in w}
    return {k: float(v/s) for k, v in zip(w.keys(), vals)}

def compute_scores(scorecard: pd.DataFrame, weights_used: dict, dims: list[str], apply_recency: bool):
    df = scorecard.copy()
    df = coerce_numeric(df, dims + (["RECENCY"] if "RECENCY" in df.columns else []))
    # Weighted sum
    w_vec = np.array([weights_used[d] for d in dims], dtype=float)
    x = df[dims].to_numpy(dtype=float)
    scores = np.nansum(x * w_vec, axis=1)
    if apply_recency and "RECENCY" in df.columns:
        rec = df["RECENCY"].to_numpy(dtype=float)
        scores = scores * np.where(np.isfinite(rec), rec, 1.0)
    df["Score"] = scores
    df["Rank"] = df["Score"].rank(ascending=False, method="min").astype(int)
    df = df.sort_values(["Score","Actor"], ascending=[False, True])
    return df

def make_download_xlsx(results_df: pd.DataFrame, weights_df: pd.DataFrame, scenario_name: str) -> bytes:
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
        results_df.to_excel(writer, sheet_name="Results", index=False)
        weights_df.to_excel(writer, sheet_name="Weights_Used", index=False)
        meta = pd.DataFrame([{"Scenario": scenario_name}])
        meta.to_excel(writer, sheet_name="Meta", index=False)
    return out.getvalue()

# ---------- UI ----------
st.title("🧭 Scenario modeller (web app)")
st.caption("Loads your Excel scorecard → lets you pick or tune scenario weights → recalculates scores + ranks instantly.")

with st.sidebar:
    st.header("Inputs")
    uploaded = st.file_uploader("Upload scorecard (.xlsx)", type=["xlsx"])
    if uploaded is None:
        # Try to load default file from working directory (Streamlit Cloud / local)
        try:
            with open(DEFAULT_FILE, "rb") as f:
                file_bytes = f.read()
            st.success(f"Using bundled file: {DEFAULT_FILE}")
        except FileNotFoundError:
            st.info("Upload your workbook to begin.")
            st.stop()
    else:
        file_bytes = uploaded.getvalue()

scorecard, scen_w = load_workbook(file_bytes)

# Detect available dims in the workbook
available = [c for c in (CORE_DIMS + EXT_DIMS) if c in scorecard.columns]
has_ext = any(c in scorecard.columns for c in EXT_DIMS)

with st.sidebar:
    st.subheader("Scenario")
    scenarios = [s for s in scen_w["Scenario"].astype(str).tolist() if s and s.strip().lower() != "nan"]
    scenarios = list(dict.fromkeys([s.strip() for s in scenarios]))  # unique, preserve order
    scenario = st.selectbox("Choose scenario", options=(scenarios + ["Custom"]), index=0)
    include_ext = False
    if has_ext:
        include_ext = st.checkbox("Include extended factors (SUBSEA/ALLY/INFRA/HYBRID)", value=True)
    apply_recency = st.checkbox("Apply RECENCY multiplier (if present)", value=True)

dims = CORE_DIMS + (EXT_DIMS if (include_ext and has_ext) else [])
dims = [d for d in dims if d in scorecard.columns]

st.write("")

colA, colB = st.columns([1,2], gap="large")

# Weights editor
with colA:
    st.subheader("Weights")
    if scenario != "Custom":
        base_w = get_scenario_weights(scen_w, scenario, dims)
        w_used = normalise_weights(base_w)
        st.info("Scenario weights loaded from the spreadsheet (auto-normalised across selected dimensions).")
        w_df = pd.DataFrame({"Dimension": list(w_used.keys()), "Weight": list(w_used.values())})
        st.dataframe(w_df, use_container_width=True, hide_index=True)
    else:
        st.info("Set custom weights (they will be auto-normalised).")
        custom = {}
        for d in dims:
            default = 1.0 / len(dims) if len(dims) else 0.0
            custom[d] = st.slider(d, min_value=0.0, max_value=1.0, value=float(default), step=0.01)
        w_used = normalise_weights(custom)
        w_df = pd.DataFrame({"Dimension": list(w_used.keys()), "Weight": list(w_used.values())})
        st.dataframe(w_df, use_container_width=True, hide_index=True)

    st.caption(f"Dimensions used: {', '.join(dims) if dims else '(none found)'}")
    st.caption(f"Sum weights: {sum(w_used.values()):.3f}")

# Results
with colB:
    st.subheader("Results")
    results = compute_scores(scorecard, w_used, dims, apply_recency=apply_recency)

    top_n = st.slider("Show Top N", 5, min(50, len(results)), 15)
    top = results.head(top_n)

    # Bar chart (index = Actor)
    chart_df = top.set_index("Actor")[["Score"]]
    st.bar_chart(chart_df, height=350)

    show_cols = [c for c in ["Group","Actor","Score","Rank","Year","Updated_recently"] if c in results.columns]
    # Also show some dims optionally
    dim_preview = st.multiselect("Add dimension columns to table", options=dims, default=dims[:4])
    show_cols += dim_preview

    st.dataframe(top[show_cols], use_container_width=True, hide_index=True)

    # Download
    weights_out = pd.DataFrame({"Dimension": list(w_used.keys()), "Weight": list(w_used.values())})
    dl = make_download_xlsx(results[["Group","Actor","Score","Rank"] + [c for c in ["Year","Updated_recently"] if c in results.columns] + dims],
                            weights_out,
                            scenario)
    st.download_button(
        "⬇️ Download results (.xlsx)",
        data=dl,
        file_name=f"scenario_results_{scenario.replace(' ','_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

with st.expander("Data preview (Scorecard sheet)"):
    st.dataframe(scorecard.head(25), use_container_width=True)

with st.expander("How the score is calculated"):
    st.markdown(
        """
        **Score = Σ (dimension_score × weight_used)**  
        If **RECENCY** is present and enabled: **Score = Score × RECENCY**  

        Notes:
        - Weights are **auto-normalised** across the selected dimensions so they always sum to 1.
        - Use the sidebar toggle to include/exclude the extended factors (SUBSEA/ALLY/INFRA/HYBRID).
        """
    )
