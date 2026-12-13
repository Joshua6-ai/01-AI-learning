import streamlit as st
import os
import pandas as pd
from openai import OpenAI

# 1. 页面基础设置
st.set_page_config(page_title="供应链异常分析专家", page_icon="🚨", layout="wide")
st.title("🚨 全球仓储物流异常分析助手")

# 2. 检查 API Key (兼容本地和云端)
api_key = None
try:
    # 尝试从 Streamlit 云端配置读取
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    # 如果云端没配置，再尝试从本地环境变量读取
    api_key = os.environ.get("ZHIPU_API_KEY")

if not api_key:
    st.error("❌ 错误：没有找到 API Key，请配置环境变量或 Streamlit Secrets。")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 3. 初始化网页记忆 (防止点下载后页面数据消失)
if 'file_report' not in st.session_state:
    st.session_state['file_report'] = None
if 'text_report' not in st.session_state:
    st.session_state['text_report'] = None

# 4. AI 分析函数 (只负责写报告，不负责算数)
def analyze_batch(df):
    analyze_count = 5 
    df_subset = df.head(analyze_count)
    data_text = df_subset.to_string(index=False) 
    
    prompt = f"""
    你是一个资深的企业 IT 供应链系统专家。请分析以下批量导出的异常数据（共提取了 {len(df_subset)} 条进行抽样分析）：
    {data_text}
    
    请严格按以下要求输出：
    1. 【全局总结】：一段话，不超过50字。
    2. 【逐条诊断】：Markdown 表格，包含：接口日志ID、异常定性(10字内)、责任方(OMS/WMS等)、执行动作(20字内)。
    3. 【阶段性整治建议】：2 条系统性建议。
    注意：千万不要输出多余的废话，直接给结果。
    """
    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[
                {"role": "system", "content": "你是一个极其追求效率的供应链系统IT专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"分析报错：{e}"

# 5. 界面布局：左右分栏
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 数据输入")
    tab1, tab2 = st.tabs(["📁 上传文件 (CSV)", "📝 手动粘贴"])
    
    with tab1:
        uploaded_file = st.file_uploader("请上传导出的异常数据 CSV 文件", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            
            # 💡 核心修复：清洗列名中的隐藏空格和 BOM 字符（解决“发送方”认不出的问题）
            df.columns = df.columns.str.strip().str.replace('\ufeff', '')
            
            st.write(f"✅ 成功读取 {len(df)} 条数据，完整预览如下：")
            st.dataframe(df) 
            st.warning(f"💡 提示：为节省额度，AI 将抽样诊断前 5 条数据。")
            
            analyze_btn_file = st.button("🚀 开始批量诊断", type="primary", use_container_width=True)
            
            if analyze_btn_file:
                with st.spinner("AI 正在生成分析报告..."):
                    report = analyze_batch(df)
                    st.session_state['file_report'] = report
            
    with tab2:
        exception_data = st.text_area("请粘贴异常数据：", height=150)
        analyze_btn_text = st.button("🚀 开始诊断 (手动)", type="primary", use_container_width=True)
        
        if analyze_btn_text and exception_data.strip():
            with st.spinner("AI 正在深度分析中..."):
                df_single = pd.DataFrame([{"异常详情": exception_data}])
                report = analyze_batch(df_single)
                st.session_state['text_report'] = report

with col2:
    st.subheader("📊 诊断报告")
    
    # 渲染文件分析结果
    if st.session_state['file_report'] is not None:
        st.write("**📌 异常数据来源分布（按发送方统计）**")
        
        # 用代码直接统计，不依赖 AI
        if "发送方" in df.columns:
            sender_counts = df["发送方"].value_counts().reset_index()
            sender_counts.columns = ['发送方', '异常数量']
            st.bar_chart(sender_counts, x='发送方', y='异常数量', color="#FF4B4B")
        else:
            st.info("未在数据中识别到‘发送方’列，跳过图表展示。")
            
        st.divider()

        st.success("✅ 批量诊断完成")
        st.markdown(st.session_state['file_report'])
        
        st.divider()
        report_bytes = st.session_state['file_report'].encode('utf-8')
        st.download_button(
            label="📥 下载分析报告 (Markdown格式)",
            data=report_bytes,
            file_name="异常分析报告.md",
            mime="text/markdown",
            use_container_width=True
        )
        
    # 渲染手动粘贴分析结果
    elif st.session_state['text_report'] is not None:
        st.success("✅ 深度诊断完成")
        st.markdown(st.session_state['text_report'])
        
        st.divider()
        report_bytes = st.session_state['text_report'].encode('utf-8')
        st.download_button(
            label="📥 下载分析报告 (Markdown格式)",
            data=report_bytes,
            file_name="单条异常分析报告.md",
            mime="text/markdown",
            use_container_width=True
        )