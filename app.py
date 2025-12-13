import streamlit as st
import numpy as np
import pandas as pd
import os
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# CONFIG
# ----------------------------
IMG_DIR = "img_align_celeba"
EMB_PATH = "celeba_test_emb.npz"
ATTR_PATH = "list_attr_celeba.csv"
TOP_K = 5

st.set_page_config(page_title="Attribute-Based Face Retrieval", layout="wide")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_embeddings():
    data = np.load(EMB_PATH, allow_pickle=True)
    return data["image_id"], data["emb"]

@st.cache_data
def load_attributes():
    df = pd.read_csv(ATTR_PATH)
    return df.columns[1:].tolist()  # 40 attributes

image_ids, embeddings = load_embeddings()
attr_names = load_attributes()
attr_to_idx = {a: i for i, a in enumerate(attr_names)}

# ----------------------------
# SIDEBAR: QUERY BUILDER
# ----------------------------
st.sidebar.title("Attribute Query")

st.sidebar.markdown("Select **required** and **forbidden** attributes.")

positive_attrs = st.sidebar.multiselect(
    "Must have (+)",
    options=attr_names
)

negative_attrs = st.sidebar.multiselect(
    "Must NOT have (-)",
    options=attr_names
)

# ----------------------------
# BUILD QUERY VECTOR
# ----------------------------
def build_query_vector(pos, neg):
    q = np.full(len(attr_names), 0.5, dtype=np.float32)

    for a in pos:
        q[attr_to_idx[a]] = 1.0
    for a in neg:
        q[attr_to_idx[a]] = 0.0

    return q

# ----------------------------
# RETRIEVAL
# ----------------------------
def retrieve(q_vec, embeddings, k=5):
    sims = cosine_similarity(q_vec.reshape(1, -1), embeddings)[0]
    idx = np.argsort(sims)[::-1][:k]
    return idx, sims[idx]

# ----------------------------
# MAIN UI
# ----------------------------
st.title("🔍 Attribute-Based Face Retrieval System")
st.markdown(
    "Search faces using **semantic attributes** like *Smiling*, *Male*, *Eyeglasses*, etc."
)

if st.button("Search"):
    q_vec = build_query_vector(positive_attrs, negative_attrs)
    top_idx, scores = retrieve(q_vec, embeddings, TOP_K)

    cols = st.columns(TOP_K)

    for col, i, score in zip(cols, top_idx, scores):
        img_path = os.path.join(IMG_DIR, image_ids[i])
        img = Image.open(img_path).convert("RGB")

        col.image(img, use_container_width=True)

        col.caption(f"{image_ids[i]}\nScore: {score:.2f}")
