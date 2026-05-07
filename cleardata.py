import pandas as pd
import asyncio
import httpx
from tqdm.asyncio import tqdm

# --- 配置区 ---
API_KEY = "sk-dd596c9dd026412cbab52342218009a4"
BASE_URL = "https://api.deepseek.com/chat/completions"
INPUT_FILE = "emotion_data_cleaned.csv"
OUTPUT_FILE = "emotion_data_refined.csv"

# 并发数：根据你的 API 权重调整，免费版建议 3-5，付费版可以开到 10-20
CONCURRENT_REQUESTS = 5
BATCH_SIZE = 15

EMOTION_MAP = {0: '中性', 1: '愤怒', 2: '惊奇', 3: '快乐', 4: '悲伤', 5: '愤怒', 6: '恐惧'}


async def get_labels_async(client, texts):
    prompt = f"你是一个情绪识别专家。请按顺序对以下文本进行分类：[愤怒, 厌恶, 恐惧, 开心, 中性, 悲伤, 惊讶]。仅返回标签列表，用逗号隔开。\n文本：\n" + "\n".join(
        [f"{i + 1}. {t}" for i, t in enumerate(texts)])

    try:
        response = await client.post(
            BASE_URL,
            json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0
            },
            timeout=60.0
        )
        res_json = response.json()
        content = res_json['choices'][0]['message']['content'].strip()
        results = [r.strip().replace('"', '') for r in content.replace('，', ',').split(',')]

        if len(results) != len(texts):
            return [-1] * len(texts)
        return [EMOTION_MAP.get(r, -1) for r in results]
    except Exception as e:
        return [-1] * len(texts)


async def main():
    df = pd.read_csv(INPUT_FILE)
    texts = df['text'].tolist()
    all_results = [None] * len(texts)

    # 使用 Semaphore 控制并发频率
    sem = asyncio.Semaphore(CONCURRENT_REQUESTS)

    async def sem_task(start_idx, batch):
        async with sem:
            res = await get_labels_async(client, batch)
            all_results[start_idx: start_idx + len(batch)] = res

    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {API_KEY}"}) as client:
        tasks = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i: i + BATCH_SIZE]
            tasks.append(sem_task(i, batch))

        # tqdm 显示进度
        await tqdm.gather(*tasks, desc="⚡ 极速异步清洗中")

    df['new_label'] = all_results
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"\n清洗完成！结果保存至 {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())