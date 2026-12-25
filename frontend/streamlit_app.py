import os

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Finance RAG Advanced", layout="wide")

st.title("金融研报 / 年报 RAG 问答系统")
st.caption("FastAPI + Hybrid Search + Rerank + Citations + Chat History")

if "history" not in st.session_state:
    st.session_state["history"] = []

with st.sidebar:
    st.header("参数")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    overlap = st.slider("Overlap", 0, 300, 120, 20)
    top_k = st.slider("Top K", 1, 10, 5, 1)
    candidate_k = st.slider("Candidate K", 5, 30, 12, 1)

    st.divider()
    if st.button("清空对话历史"):
        st.session_state["history"] = []

uploaded_file = st.file_uploader("上传 PDF", type=["pdf"])

if uploaded_file and st.button("上传并建立索引", type="primary"):
    with st.spinner("正在上传、解析、切块、embedding、建立 hybrid index..."):
        response = requests.post(
            f"{API_URL}/documents",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            data={"chunk_size": chunk_size, "overlap": overlap},
            timeout=180,
        )

    if response.ok:
        data = response.json()
        st.session_state["collection_name"] = data["collection_name"]
        st.session_state["filename"] = data["filename"]
        st.success(
            f'索引完成：{data["filename"]} | {data["page_count"]} 页 | {data["chunk_count"]} chunks'
        )
    else:
        st.error(response.text)

if "collection_name" in st.session_state:
    st.divider()
    st.subheader(f'向文档提问：{st.session_state["filename"]}')

    question = st.text_input("输入你的问题", placeholder="例如：公司 2025 年收入增长的主要原因是什么？")

    if st.button("生成答案") and question:
        payload = {
            "collection_name": st.session_state["collection_name"],
            "question": question,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "history": st.session_state["history"],
        }

        with st.spinner("正在 hybrid search、rerank 并生成答案..."):
            response = requests.post(f"{API_URL}/ask", json=payload, timeout=180)

        if not response.ok:
            st.error(response.text)
        else:
            data = response.json()
            answer = data["answer"]
            contexts = data["contexts"]

            st.session_state["history"].append(
                {
                    "question": question,
                    "answer": answer,
                }
            )

            st.markdown("### 答案")
            st.write(answer)

            st.markdown("### 引用片段")
            for index, item in enumerate(contexts, start=1):
                score = item.get("rerank_score", 0)
                with st.expander(
                    f'引用 {index} | 第 {item["page"]} 页 | rerank={score:.3f} | {item["source"]}'
                ):
                    st.write(item["text"])
                    st.caption(
                        f'vector={item.get("vector_score", 0):.3f} | '
                        f'bm25={item.get("bm25_score", 0):.3f}'
                    )

    if st.session_state["history"]:
        st.divider()
        st.markdown("### 对话历史")
        for index, turn in enumerate(st.session_state["history"], start=1):
            with st.expander(f"第 {index} 轮：{turn['question']}"):
                st.write(turn["answer"])
else:
    st.info("请先上传 PDF 并建立索引。")
