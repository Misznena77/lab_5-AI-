"""
Question 2 - Python: Computer Vision
CPU-based image classification web app using PyTorch (ResNet-18) and Streamlit.

Run with:
    pip install streamlit torch torchvision pillow pandas altair
    streamlit run cv_app.py
"""

# =====================================================================
# STEP 2: Import the required libraries
# (Streamlit, PyTorch, Torchvision, PIL and Pandas)
# =====================================================================
import time

import streamlit as st

# =====================================================================
# STEP 1: Create the Streamlit app and configure page title + layout
# (done before the heavy imports so the page is not blank while loading)
# =====================================================================
st.set_page_config(
    page_title="CPU Image Classifier | ResNet-18",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ CPU-Based Image Classification Web App")
st.write(
    "This app classifies images with a **pre-trained ResNet-18** "
    "(trained on ImageNet, 1,000 classes) using **PyTorch** on the **CPU**, "
    "served through **Streamlit**."
)

# Heavy libraries (PyTorch / Torchvision) can take a while to import the first time
with st.spinner("Loading PyTorch and Torchvision... (first run can take up to a minute)"):
    import altair as alt                  # ships with Streamlit, used for the bar chart
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import models

# =====================================================================
# STEP 3: Configure the application to run only on CPU
# =====================================================================
DEVICE = torch.device("cpu")      # force CPU, even if a GPU is available
torch.set_num_threads(max(1, torch.get_num_threads()))  # use available CPU cores


# =====================================================================
# STEP 4: Load a pre-trained ResNet-18 and set it to evaluation mode
# =====================================================================
@st.cache_resource(show_spinner="Loading ResNet-18 weights (downloads ~45 MB on first run)...")
def load_model():
    """Load ResNet-18 with its ImageNet weights (downloaded once, then cached)."""
    weights = models.ResNet18_Weights.DEFAULT        # IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()                                     # evaluation mode: no dropout / BN updates
    return model, weights


model, weights = load_model()

# Class names come with the weights, so no extra download is needed
labels = weights.meta["categories"]

# =====================================================================
# STEP 5: Apply the recommended preprocessing for the ResNet-18 weights
# (Resize 256 -> CenterCrop 224 -> ToTensor -> Normalize with ImageNet mean/std)
# =====================================================================
preprocess = weights.transforms()

# ---------------------------------------------------------------------
# Sidebar: system information and the process path
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ System Configuration")
    st.write(f"**Device:** `{DEVICE}`")
    st.write(f"**PyTorch:** `{torch.__version__}`")
    st.write(f"**CPU threads:** `{torch.get_num_threads()}`")
    st.write("**Model:** ResNet-18 (`ResNet18_Weights.DEFAULT`)")
    st.write(f"**Number of classes:** `{len(labels)}`")
    st.write(f"**Model in eval mode:** `{not model.training}`")

    st.header("🧭 Process Path")
    st.markdown(
        """
1. **Upload** image (JPG / PNG)
2. **Convert** to RGB with PIL
3. **Preprocess**: resize 256 → center-crop 224 → tensor → normalize
4. **Add batch dimension** → `[1, 3, 224, 224]`
5. **Inference** on CPU with `torch.no_grad()`
6. **Softmax** turns 1,000 logits into probabilities
7. **Top-5** classes selected with `torch.topk`
8. **Display** table + bar chart
"""
    )

    with st.expander("Preprocessing transforms used"):
        st.code(str(preprocess))


# =====================================================================
# Helper: STEP 7 + STEP 8 (tensor conversion, inference, softmax, top-5)
# =====================================================================
def classify(image: Image.Image, top_k: int = 5):
    # STEP 7: convert the image into a tensor and run inference without gradients
    input_tensor = preprocess(image)                 # [3, 224, 224]
    input_batch = input_tensor.unsqueeze(0).to(DEVICE)  # [1, 3, 224, 224]

    start = time.perf_counter()
    with torch.no_grad():                            # no gradient computation
        logits = model(input_batch)                  # [1, 1000]
    elapsed_ms = (time.perf_counter() - start) * 1000

    # STEP 8: softmax -> probabilities, then take the top-5 classes
    probabilities = F.softmax(logits[0], dim=0)
    top_prob, top_idx = torch.topk(probabilities, top_k)

    results = pd.DataFrame({
        "Rank": range(1, top_k + 1),
        "Label": [labels[i] for i in top_idx.tolist()],
        "Probability": top_prob.tolist(),
    })
    return results, elapsed_ms, tuple(input_batch.shape)


# =====================================================================
# STEP 9: Visualise the prediction probabilities with a bar chart
# =====================================================================
def probability_bar_chart(df: pd.DataFrame):
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            y=alt.Y("Label:N", sort="-x", title=None),
            tooltip=["Rank", "Label", alt.Tooltip("Probability:Q", format=".2%")],
        )
        .properties(height=220)
    )
    st.altair_chart(chart, use_container_width=True)


# =====================================================================
# STEP 6: User interface to upload one or more images (JPG / PNG)
# =====================================================================
uploaded_files = st.file_uploader(
    "Upload one or more images (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,   # allows testing with multiple images (Step 10)
)

if not uploaded_files:
    st.info("👆 Upload one or more images to start classifying.")
    st.stop()

summary_rows = []

for uploaded_file in uploaded_files:
    st.divider()
    st.subheader(f"📄 {uploaded_file.name}")

    image = Image.open(uploaded_file).convert("RGB")
    results, elapsed_ms, input_shape = classify(image)

    col_img, col_res = st.columns([1, 2])

    with col_img:
        st.image(image, caption=f"Original size: {image.size[0]}×{image.size[1]}",
                 use_container_width=True)

    with col_res:
        top1 = results.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Top-1 prediction", top1["Label"])
        m2.metric("Confidence", f"{top1['Probability']:.2%}")
        m3.metric("CPU inference time", f"{elapsed_ms:.1f} ms")

        st.write("**🔍 Top-5 Predictions**")
        st.dataframe(
            results.style.format({"Probability": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )

        st.write("**📊 Prediction Probabilities**")
        probability_bar_chart(results)

        st.caption(f"Input tensor shape: {list(input_shape)} | device: {DEVICE}")

    summary_rows.append({
        "Image": uploaded_file.name,
        "Top-1 Label": top1["Label"],
        "Top-1 Probability": top1["Probability"],
        "Top-2 Label": results.iloc[1]["Label"],
        "Inference (ms)": round(elapsed_ms, 1),
    })

# =====================================================================
# STEP 10: Summary across all tested images (to support the discussion)
# =====================================================================
st.divider()
st.header("🧪 Test Summary (all images)")

summary = pd.DataFrame(summary_rows)
st.dataframe(
    summary.style.format({"Top-1 Probability": "{:.2%}"}),
    hide_index=True,
    use_container_width=True,
)


def confidence_level(p: float) -> str:
    if p >= 0.80:
        return "High"
    if p >= 0.50:
        return "Medium"
    return "Low"


summary["Confidence Level"] = summary["Top-1 Probability"].apply(confidence_level)
counts = summary["Confidence Level"].value_counts()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Images tested", len(summary))
c2.metric("High confidence (≥80%)", int(counts.get("High", 0)))
c3.metric("Medium (50–80%)", int(counts.get("Medium", 0)))
c4.metric("Low (<50%)", int(counts.get("Low", 0)))

st.markdown(
    """
**How to read the results**

- **High confidence (≥ 80%)**: the object is clear, centred and is one of the 1,000 ImageNet classes.
- **Medium (50–80%)**: the model is fairly sure, but similar classes compete
  (e.g. different dog breeds, *laptop* vs *notebook*).
- **Low (< 50%)**: the image contains several objects, is cluttered, poorly lit, or shows
  something **not in ImageNet** (e.g. a person's face, a cartoon, text). ResNet-18 can only
  choose from its 1,000 trained classes, so it picks the closest one.
- The center crop (224×224) may cut off objects at the edge of the image.
- CPU inference time for ResNet-18 is usually tens of milliseconds per image.
"""
)