import os
from openai import OpenAI

# 1. 读取智谱的 API Key
api_key = os.environ.get("ZHIPU_API_KEY")
if not api_key:
    print("❌ 错误：没有找到 API Key，请确认你在终端里执行了 export ZHIPU_API_KEY 命令！")
    exit()

# 2. 初始化客户端，连接智谱 AI
client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)

# 3. 准备异常数据
exception_data = """
- 接口日志ID: a4253f8d769949c1b51c00275c795634
- 创建日期: 2026-12-10 21:17:01
- 事件描述: 库存锁定标准服务
- 事件名称: OPEN_LOCK_EVENT
- 事件状态: 失败
- 发送方: OMS
- 接收方: WMS
- 重试次数: 0
- traceId: sat2qzsmy0fk
"""

# 4. 编写 Prompt
prompt = f"""
你是一个极其追求效率的资深企业 IT 供应链系统专家。
请不要说任何废话，不要输出多余的“分析”或“推理”过程。直接面向业务人员输出结论。

请分析以下系统接口异常数据，并严格按照以下 4 个模块输出：

1. 【异常定性】：最多15个字，直接告诉我这是什么性质的问题（如：网络超时、死锁阻塞、数据缺失、权限拒绝等）。
2. 【根因定位】：最多30个字，结合数据里的“发送方”、“接收方”和“重试次数”，直接指出最可能的核心原因。
3. 【业务影响】：最多20个字，说明影响了谁（如：影响订单下发、影响仓库上架）。
4. 【执行动作】：必须给出 1 到 2 条具体的、可以直接执行的动作（例如：请运维检查XXX、请XX系统重推、请通知XX业务员处理）。每条动作不得超过 20 个字，必须指明责任方。

待分析的异常数据：
{exception_data}
"""

print("正在请求 AI 分析，请稍候...\n")

# 5. 调用大模型（注意这里换成了智谱的免费模型 glm-4-flash）
try:
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {"role": "system", "content": "你是一个专业的供应链系统IT支持专家。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    print("========== AI 分析结果 ==========")
    print(response.choices[0].message.content)
except Exception as e:
    print("❌ 运行发生报错，错误信息如下：")
    print(e)