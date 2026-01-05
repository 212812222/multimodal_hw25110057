import streamlit as st
import chromadb
from chromadb.config import Settings
from utils.embedder import get_text_embedding
from utils.image_embedder import encode_text
from PIL import Image
import os

# ====== ChromaDB ======
client = chromadb.Client(
    Settings(persist_directory="vectordb", anonymized_telemetry=False)
)

paper_collection = client.get_or_create_collection("papers")
image_collection = client.get_or_create_collection("images")

st.set_page_config(page_title="Local Multimodal AI Agent", layout="wide")

st.title("🤖 本地多模态 AI 文献与图像管理助手")

# ====== Tabs ======
tab1, tab2 = st.tabs(["📄 论文语义搜索", "🖼 以文搜图"])

# ==============================
# 📄 论文语义搜索
# ==============================
with tab1:
    st.subheader("📄 文献语义搜索")

    query = st.text_input("请输入你的问题：", "Transformer 的核心思想是什么？")

    if st.button("🔍 搜索论文"):
        query_emb = get_text_embedding(query)
        results = paper_collection.query(
            query_embeddings=[query_emb],
            n_results=5
        )

        for i, doc_id in enumerate(results["ids"][0]):
            st.markdown(f"**{i+1}. {doc_id}**")

# ==============================
# 🖼 以文搜图
# ==============================
with tab2:
    st.subheader("🖼 图像语义搜索")

    query = st.text_input("请输入图像描述：", "海边的日落")

    if st.button("🔍 搜索图片"):
        st.caption(f"📝 开始咯，正在搜索 {query} 相关的图片...")
        query_emb = encode_text(query)
        results = image_collection.query(
            query_embeddings=[query_emb],
            n_results=3
        )

        cols = st.columns(3)

        for i in range(len(results["documents"][0])):
            path = results["documents"][0][i]
            caption = results["metadatas"][0][i]["caption"]

            with cols[i]:
                st.image(Image.open(path), use_container_width=True)
                st.caption(f"📝 {caption}")
