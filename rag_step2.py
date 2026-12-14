import os
import math
from openai import OpenAI

# 1. 检查 API Key（复用昨天本地终端的环境变量）
api_key = os.environ.get("ZHIPU_API_KEY")
if not api_key:
    print("❌ 没有找到 ZHIPU_API_KEY，请先在终端执行 export ZHIPU_API_KEY=\"你的Key\"")
    exit()

client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 2. 读取并切分 SOP（复用昨天的逻辑）
with open("sop.txt", "r", encoding="utf-8") as f:
    content = f.read()

chunks = [c.strip() for c in content.split("\n\n") if c.strip()]

# 3. 定义一个获取向量的小函数
def get_embedding(text):
    response = client.embeddings.create(
        model="embedding-2",
        input=text
    )
    return response.data[0].embedding

# 4. 把 4 个 SOP 块全部转成向量
print(f"正在把 {len(chunks)} 个知识块转换成向量...\n")
chunk_vectors = []
for chunk in chunks:
    vec = get_embedding(chunk)
    chunk_vectors.append(vec)

print(f"✅ 向量化完成！每个向量长度（维度）为：{len(chunk_vectors[0])}")
print(f"前 5 个数字长这样：{chunk_vectors[0][:5]}\n")

# 5. 定义一个计算余弦相似度的函数（纯 Python，不依赖额外库）
def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)

# 6. 模拟一条真实异常，去 SOP 里检索
query = "OMS向WMS发送库存锁定请求失败，已经重试了5次"
print(f"🔍 当前异常描述：{query}\n")

query_vector = get_embedding(query)

# 7. 计算异常描述与每个 SOP 块的相似度
scores = []
for i, vec in enumerate(chunk_vectors):
    score = cosine_similarity(query_vector, vec)
    scores.append((i, score))

# 按相似度从高到低排序
scores.sort(key=lambda x: x[1], reverse=True)

print("📊 各 SOP 块与当前异常的相似度排名：")
for i, score in scores:
    print(f"  知识块 {i+1}：相似度 {score:.4f}")

best_index = scores[0][0]
print("\n🎯 最匹配的 SOP 规则为：")
print(chunks[best_index])