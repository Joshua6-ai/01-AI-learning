import os
import math
from openai import OpenAI

# 1. 检查 API Key
api_key = os.environ.get("ZHIPU_API_KEY")
if not api_key:
    print("❌ 没有找到 ZHIPU_API_KEY，请先在终端执行 export ZHIPU_API_KEY=\"你的Key\"")
    exit()

client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 2. 读取并切分 SOP
with open("sop.txt", "r", encoding="utf-8") as f:
    content = f.read()
chunks = [c.strip() for c in content.split("\n\n") if c.strip()]

# 3. 向量化 + 余弦相似度（复用上一步）
def get_embedding(text):
    response = client.embeddings.create(model="embedding-2", input=text)
    return response.data[0].embedding

def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)

chunk_vectors = [get_embedding(c) for c in chunks]

# 4. 当前异常
exception_data = """
- 接口日志ID: 0001
- 创建日期: 20260309
- 事件描述: 库存锁定标准服务
- 事件名称: OPEN_LOCK_EVENT
- 事件状态: 未处理
- 发送方: OMS
- 接收方: WMS
- 重试次数: 5
"""

query = "OMS向WMS发送库存锁定请求失败，已经重试了5次"
query_vector = get_embedding(query)

# 5. 找出最匹配的 1 条 SOP
scores = [(i, cosine_similarity(query_vector, vec)) for i, vec in enumerate(chunk_vectors)]
best_index, best_score = max(scores, key=lambda x: x[1])
retrieved_sop = chunks[best_index]

print(f"🎯 已检索到最匹配规则（相似度 {best_score:.4f}）：\n{retrieved_sop}\n")
print("正在结合公司 SOP 生成处理建议...\n")

# 6. 拼装 RAG 提示词：SOP + 异常数据
prompt = f"""
你是一个严格遵循公司制度的企业 IT 供应链专家。
请严格依据下面提供的《公司异常处理 SOP》来分析异常，不得脱离 SOP 自由发挥，不要给通用的“检查网络”之类废话。

【公司 SOP 依据】
{retrieved_sop}

【待分析的异常数据】
{exception_data}

请按以下格式输出：
1. 【命中规则】：写明引用了哪条规则。
2. 【异常定性】：不超过15字。
3. 【处理动作】：严格按 SOP 给出具体动作，并明确责任方，不超过50字。
"""

# 7. 调用免费的 glm-4-flash 生成最终答案
response = client.chat.completions.create(
    model="glm-4-flash",
    messages=[
        {"role": "system", "content": "你是一个严格按公司 SOP 办事的供应链系统专家。"},
        {"role": "user", "content": prompt}
    ],
    temperature=0.1
)

print("========== RAG 增强分析结果 ==========")
print(response.choices[0].message.content)