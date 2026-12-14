# 1. 读取 sop.txt 文件
# encoding="utf-8" 是为了保证中文正常读取，不会乱码
with open("sop.txt", "r", encoding="utf-8") as f:
    content = f.read()

# 2. 按“空行”切分知识块
# split("\n\n") 的意思是遇到连续两个换行符就切一刀
raw_chunks = content.split("\n\n")

# 3. 清理每个知识块两端的空格，并去掉空块
chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]

# 4. 输出切分结果，检查是否符合预期
print(f"✅ 成功切分为 {len(chunks)} 个知识块：\n")

for i, chunk in enumerate(chunks, start=1):
    print(f"========== 知识块 {i} ==========")
    print(chunk)
    print()