# database.py —— 对话情绪数据库模块
# 使用 SQLite，无需额外安装，Python 自带

import sqlite3
import os
from datetime import datetime

DB_PATH = "./emotion_records.db"

# ==================== 初始化数据库 ====================
def init_db():
    """创建数据库和表（如果不存在）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT    NOT NULL DEFAULT 'anonymous',
            text        TEXT    NOT NULL,
            emotion     TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            all_scores  TEXT    NOT NULL,
            verified    INTEGER NOT NULL DEFAULT 0,
            true_label  TEXT,
            created_at  TEXT    NOT NULL
        )
    """)
    # verified=0 表示未人工校验，verified=1 表示已校验
    # true_label 存人工校正后的标签（用于后续增量训练）

    conn.commit()
    conn.close()
    print(f"✓ 数据库已就绪: {os.path.abspath(DB_PATH)}")


# ==================== 写入一条记录 ====================
def save_record(text: str, emotion: str, confidence: float,
                all_scores: dict, user_id: str = "anonymous") -> int:
    """
    保存一条对话情绪记录，返回新记录的 id。
    """
    import json
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO conversations
            (user_id, text, emotion, confidence, all_scores, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        text,
        emotion,
        round(confidence, 4),
        json.dumps(all_scores, ensure_ascii=False),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    ))

    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id


# ==================== 查询记录 ====================
def query_records(limit: int = 20, user_id: str = None,
                  emotion: str = None, only_unverified: bool = False) -> list[dict]:
    """
    查询记录，支持按 user_id / emotion / 是否校验 过滤。
    """
    import json
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    conditions = []
    params = []

    if user_id:
        conditions.append("user_id = ?")
        params.append(user_id)
    if emotion:
        conditions.append("emotion = ?")
        params.append(emotion)
    if only_unverified:
        conditions.append("verified = 0")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    cursor.execute(f"""
        SELECT * FROM conversations
        {where}
        ORDER BY created_at DESC
        LIMIT ?
    """, params + [limit])

    rows = cursor.fetchall()
    conn.close()

    result = []
    for row in rows:
        d = dict(row)
        d["all_scores"] = json.loads(d["all_scores"])
        result.append(d)
    return result


# ==================== 校验 / 修正标签 ====================
def verify_record(record_id: int, true_label: str):
    """
    人工校正某条记录的标签，标记为已校验。
    用于后续增量训练时使用 true_label 而非模型预测的 emotion。
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE conversations
        SET verified = 1, true_label = ?
        WHERE id = ?
    """, (true_label, record_id))
    conn.commit()
    conn.close()


# ==================== 导出训练数据 ====================
def export_for_training(output_csv: str = "new_training_data.csv",
                        verified_only: bool = True) -> int:
    """
    导出数据库中的记录为 CSV，用于模型增量训练。
    verified_only=True 时只导出人工校验过的数据（质量更高）。
    返回导出的行数。
    """
    import json
    import csv

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if verified_only:
        cursor.execute("""
            SELECT text, true_label as label FROM conversations
            WHERE verified = 1 AND true_label IS NOT NULL
        """)
    else:
        cursor.execute("""
            SELECT text, emotion as label FROM conversations
        """)

    rows = cursor.fetchall()
    conn.close()

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"text": row["text"], "label": row["label"]})

    print(f"✓ 已导出 {len(rows)} 条记录到 {output_csv}")
    return len(rows)


# ==================== 统计信息 ====================
def get_stats() -> dict:
    """返回数据库基本统计信息"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM conversations")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM conversations WHERE verified = 1")
    verified = cursor.fetchone()[0]

    cursor.execute("""
        SELECT emotion, COUNT(*) as cnt
        FROM conversations
        GROUP BY emotion
        ORDER BY cnt DESC
    """)
    emotion_dist = {row[0]: row[1] for row in cursor.fetchall()}

    conn.close()

    return {
        "total":        total,
        "verified":     verified,
        "unverified":   total - verified,
        "emotion_dist": emotion_dist,
    }


# ==================== 初始化 ====================
init_db()


# ==================== 简单测试（直接运行此文件时）====================
if __name__ == "__main__":
    print("\n=== 数据库功能测试 ===\n")

    # 写入测试数据
    id1 = save_record(
        text="我今天真的好开心！",
        emotion="happy",
        confidence=0.85,
        all_scores={"happy": 0.85, "neutral": 0.08, "surprised": 0.04,
                    "angry": 0.01, "sad": 0.01, "disgusted": 0.005, "fearful": 0.005},
        user_id="user_001"
    )
    id2 = save_record(
        text="这也太烦了吧！",
        emotion="angry",
        confidence=0.72,
        all_scores={"angry": 0.72, "disgusted": 0.15, "neutral": 0.08,
                    "sad": 0.03, "fearful": 0.01, "happy": 0.005, "surprised": 0.005},
        user_id="user_001"
    )
    print(f"写入测试记录 id={id1}, id={id2}")

    # 校验一条
    verify_record(id1, true_label="happy")
    print(f"已校验 id={id1}，true_label=happy")

    # 查询
    records = query_records(limit=5)
    print(f"\n最近 {len(records)} 条记录：")
    for r in records:
        print(f"  [{r['id']}] {r['text']} → {r['emotion']} ({r['confidence']*100:.1f}%)"
              f"  verified={r['verified']}")

    # 统计
    stats = get_stats()
    print(f"\n数据库统计：总计 {stats['total']} 条，已校验 {stats['verified']} 条")
    print(f"情绪分布：{stats['emotion_dist']}")

    # 导出
    export_for_training("new_training_data.csv", verified_only=False)