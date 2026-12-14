import streamlit as st
import os
import math
import pandas as pd
from openai import OpenAI

# 1. 页面基础设置
st.set_page_config(page_title="供应链异常分析专家", page_icon="🚨", layout="wide")
st.title("🚨 全球仓储物流异常分析助手")
st.caption("已接入公司《异常处理 SOP》知识库（RAG 检索增强）")

# 2. 检查 API Key（兼容本地和云端）
api_key = None
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except Exception:
    api_key = os.environ.get("ZHIPU_API_KEY")

if not api_key:
    st.error("❌ 错误：没有找到 API Key，请配置本地环境变量或云端 Secrets。")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 3. 初始化网页记忆
if "file_report" not in st.session_state:
    st.session_state["file_report"] = None
if "text_report" not in st.session_state:
    st.session_state["text_report"] = None
if "file_hits" not in st.session_state:
    st.session_state["file_hits"] = None
if "text_hits" not in st.session_state:
    st.session_state["text_hits"] = None
if "file_df" not in st.session_state:
    st.session_state["file_df"] = None

# 4. 工具函数：向量化与余弦相似度
def get_embedding(text):
    response = client.embeddings.create(
        model="embedding-2",
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)


# 5. 加载 SOP 并向量化（只在当前会话首次加载时执行，避免重复消耗额度）
if "sop_chunks" not in st.session_state or "sop_vectors" not in st.session_state:
    if not os.path.exists("sop.txt"):
        st.error("❌ 找不到 sop.txt，请先在项目目录创建公司异常处理 SOP 文件。")
        st.stop()

    with open("sop.txt", "r", encoding="utf-8") as f:
        sop_content = f.read()

    sop_chunks = [c.strip() for c in sop_content.split("\n\n") if c.strip()]
    sop_vectors = [get_embedding(chunk) for chunk in sop_chunks]

    st.session_state["sop_chunks"] = sop_chunks
    st.session_state["sop_vectors"] = sop_vectors

sop_chunks = st.session_state["sop_chunks"]
sop_vectors = st.session_state["sop_vectors"]


# 6. 检索最相关的 SOP 规则
def retrieve_sop(query, top_k=2):
    query_vector = get_embedding(query)
    scores = []

    for i, vec in enumerate(sop_vectors):
        score = cosine_similarity(query_vector, vec)
        scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    top_results = scores[:top_k]

    hits = []
    for idx, score in top_results:
        hits.append({
            "rule": sop_chunks[idx],
            "score": score
        })

    return hits


# 7. AI 批量分析函数：先检索 SOP，再结合 SOP 生成报告
def analyze_batch(df):
    analyze_count = 5
    df_subset = df.head(analyze_count)
    data_text = df_subset.to_string(index=False)

    # 用抽样异常内容组成检索问题
    query_text = data_text[:1500]
    hits = retrieve_sop(query_text, top_k=2)

    sop_text = "\n\n".join(
        [f"【命中SOP {i+1}】\n{hit['rule']}" for i, hit in enumerate(hits)]
    )

    prompt = f"""
你是一个严格遵循公司制度的企业 IT 供应链系统专家。
请严格依据下面提供的《公司异常处理 SOP》分析异常数据，不得脱离 SOP 自由发挥，不要输出“检查网络”这类通用废话。
如果 SOP 没有覆盖当前问题，请明确写出“SOP未覆盖，建议人工升级处理”。

【公司 SOP 依据】
{sop_text}

【待分析的异常数据（共抽取 {len(df_subset)} 条）】
{data_text}

请严格按以下格式输出：
1. 【命中规则】：写明引用了哪条 SOP 规则。
2. 【全局总结】：不超过50字，概括这批异常的最核心问题。
3. 【逐条诊断】：Markdown 表格，包含：接口日志ID、异常定性(10字内)、责任方、执行动作(20字内)。
4. 【阶段性整治建议】：2 条系统性建议。
"""

    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[
                {"role": "system", "content": "你是一个严格按公司 SOP 办事的供应链系统专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content, hits
    except Exception as e:
        return f"分析报错：{e}", hits


# 8. 手动粘贴分析函数
def analyze_text(text):
    hits = retrieve_sop(text, top_k=2)
    sop_text = "\n\n".join(
        [f"【命中SOP {i+1}】\n{hit['rule']}" for i, hit in enumerate(hits)]
    )

    prompt = f"""
你是一个严格遵循公司制度的企业 IT 供应链系统专家。
请严格依据下面提供的《公司异常处理 SOP》分析这条异常，不得脱离 SOP 自由发挥。

【公司 SOP 依据】
{sop_text}

【待分析的异常数据】
{text}

请严格按以下格式输出：
1. 【命中规则】：写明引用了哪条 SOP 规则。
2. 【异常定性】：不超过15字。
3. 【责任方】：明确系统或团队。
4. 【处理动作】：严格按 SOP 给出具体动作，不超过50字。
"""

    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[
                {"role": "system", "content": "你是一个严格按公司 SOP 办事的供应链系统专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content, hits
    except Exception as e:
        return f"分析报错：{e}", hits


# 9. 界面布局：左右分栏
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 数据输入")
    tab1, tab2 = st.tabs(["📁 上传文件 (CSV)", "📝 手动粘贴"])

    with tab1:
        uploaded_file = st.file_uploader("请上传导出的异常数据 CSV 文件", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip().str.replace("\ufeff", "")

            st.write(f"✅ 成功读取 {len(df)} 条数据，完整预览如下：")
            st.dataframe(df)
            st.warning("💡 提示：为节省额度，AI 将抽样诊断前 5 条数据，并检索公司 SOP。")

            analyze_btn_file = st.button("🚀 开始批量诊断", type="primary", use_container_width=True)

            if analyze_btn_file:
                with st.spinner("AI 正在检索 SOP 并生成分析报告..."):
                    report, hits = analyze_batch(df)
                    st.session_state["file_report"] = report
                    st.session_state["file_hits"] = hits
                    st.session_state["file_df"] = df

    with tab2:
        exception_data = st.text_area("请粘贴异常数据：", height=150)
        analyze_btn_text = st.button("🚀 开始诊断 (手动)", type="primary", use_container_width=True)

        if analyze_btn_text and exception_data.strip():
            with st.spinner("AI 正在检索 SOP 并深度分析中..."):
                report, hits = analyze_text(exception_data)
                st.session_state["text_report"] = report
                st.session_state["text_hits"] = hits


with col2:
    st.subheader("📊 诊断报告")

    # 批量文件报告
    if st.session_state["file_report"] is not None:
        if st.session_state["file_df"] is not None and "发送方" in st.session_state["file_df"].columns:
            st.write("**📌 异常数据来源分布（按发送方统计）**")
            sender_counts = st.session_state["file_df"]["发送方"].value_counts().reset_index()
            sender_counts.columns = ["发送方", "异常数量"]
            st.bar_chart(sender_counts, x="发送方", y="异常数量", color="#FF4B4B")
            st.divider()

        if st.session_state["file_hits"]:
            st.markdown("**📚 命中的公司 SOP 依据：**")
            for hit in st.session_state["file_hits"]:
                st.info(f"相似度 {hit['score']:.4f}：{hit['rule']}")

        st.success("✅ 批量诊断完成")
        st.markdown(st.session_state["file_report"])

        st.divider()
        report_bytes = st.session_state["file_report"].encode("utf-8")
        st.download_button(
            label="📥 下载分析报告 (Markdown格式)",
            data=report_bytes,
            file_name="异常分析报告.md",
            mime="text/markdown",
            use_container_width=True
        )

    # 手动粘贴报告
    elif st.session_state["text_report"] is not None:
        if st.session_state["text_hits"]:
            st.markdown("**📚 命中的公司 SOP 依据：**")
            for hit in st.session_state["text_hits"]:
                st.info(f"相似度 {hit['score']:.4f}：{hit['rule']}")

        st.success("✅ 深度诊断完成")
        st.markdown(st.session_state["text_report"])

        st.divider()
        report_bytes = st.session_state["text_report"].encode("utf-8")
        st.download_button(
            label="📥 下载分析报告 (Markdown格式)",
            data=report_bytes,
            file_name="单条异常分析报告.md",
            mime="text/markdown",
            use_container_width=True
        )