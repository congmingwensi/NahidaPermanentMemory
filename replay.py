"""Recent memory queries and local application state persistence."""
import json
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from threading import RLock

from .settings import HISTORY_TOPIC_LIMIT, MEMORY_DIR, MemorySettings
from .store import Neo4jMemoryStore
from .embedding import EmbeddingClient

APP_STATE_PATH = MEMORY_DIR / "app_state.json"
STATE_LOCK = RLock()


def get_history_memory(user_id: str, current: bool = True) -> dict[str, list[str]]:
    """默认读取 app_state 中筛选后的记忆；current=False 从 Neo4j 读取近期窗口。"""
    if current:
        return load_app_state()[1].get(user_id, {})
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    cutoff = (now - timedelta(hours=24)).strftime("%Y-%m-%d:%H")
    with closing(Neo4jMemoryStore(MemorySettings.from_env())) as store:
        topics = store.get_recent_topics(user_id, HISTORY_TOPIC_LIMIT, cutoff)
    return {
        topic["name"]: [f'{entry["updatetime"]} {entry["summary"]}' for entry in topic["entries"]]
        for topic in topics
    }


def get_topic_memory(user_id: str, topics: list[str], *, include_recent: bool = False) -> dict[str, list[str]]:
    """只读查询指定主题的最近10条；include_recent=True 时追加滚动24小时窗口。"""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("用户 ID 需要为非空字符串")
    if not isinstance(topics, list) or any(not isinstance(name, str) or not name.strip() for name in topics):
        raise ValueError("大字段名称需要为非空字符串列表")
    topics = list(dict.fromkeys(name.strip() for name in topics))
    if not topics:
        return {}
    cutoff = None
    if include_recent:
        cutoff = (datetime.now(ZoneInfo("Asia/Shanghai")) - timedelta(hours=24)).strftime("%Y-%m-%d:%H")
    with closing(Neo4jMemoryStore(MemorySettings.from_env())) as store:
        rows = store.get_recent_topics(user_id, len(topics), cutoff, topic_names=topics)
    by_name = {row["name"]: row for row in rows}
    return {
        name: [f'{entry["updatetime"]} {entry["summary"]}' for entry in by_name[name]["entries"]]
        for name in topics if name in by_name
    }


def search_history_memory(user_id: str, keywords: str) -> dict[str, list[dict]]:
    """按空白拆词，各词对全部原文取余弦相似度 >0.75 的 top3，再返回 {entry_id: [message]}。

    message 包含 message_id、content；同一 entry 下每条消息出现一次。
    原文向量首次使用时分批生成并缓存，模型变化时重算；app_state 保持原样。
    """
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("用户 ID 需要为非空字符串")
    if not isinstance(keywords, str):
        raise ValueError("keywords 需要为空格分隔的字符串")
    words = list(dict.fromkeys(keywords.split()))
    if not words:
        return {}
    settings = MemorySettings.from_env()
    with closing(Neo4jMemoryStore(settings)) as store:
        messages = store.list_message_vectors(user_id)
        if not messages:
            return {}
        with closing(EmbeddingClient(settings)) as embedding:
            missing = [message for message in messages
                       if not message.get("embedding") or message.get("embedding_model") != embedding.model]
            for offset in range(0, len(missing), 64):
                batch = missing[offset:offset + 64]
                vectors = embedding.embed_texts([message["content"] for message in batch])
                for message, vector in zip(batch, vectors):
                    message.update(embedding=vector, embedding_model=embedding.model)
                store.save_message_embeddings(user_id, batch, embedding.model)
            query_vectors = embedding.embed_texts(words)
            by_keyword = {
                word: embedding.find_topk(vector, messages, threshold=0.75, limit=3)
                for word, vector in zip(words, query_vectors)
            }
        message_ids = list(dict.fromkeys(
            match["message_id"] for matches in by_keyword.values() for match in matches
        ))
        if not message_ids:
            return {}
        rows = store.get_entries_for_messages(user_id, message_ids)
    result = {}
    seen = set()
    for row in rows:
        key = (row["entry_id"], row["message"]["message_id"])
        if key not in seen:
            result.setdefault(row["entry_id"], []).append(row["message"])
            seen.add(key)
    return result


def load_app_state() -> tuple[dict, dict, dict]:
    """从 app_state.json 返回 message_window、history_memory、background。"""
    with STATE_LOCK:
        if APP_STATE_PATH.exists():
            try:
                with APP_STATE_PATH.open("r", encoding="utf-8") as handle:
                    state = json.load(handle)
                return (
                    state.get("message_window", {}),
                    state.get("history_memory", {}),
                    state.get("background", {}),
                )
            except Exception as exc:
                print(f"读取状态失败: {exc}")
        return {}, {}, {}


def _save_app_state(message_window: dict, history_memory: dict, background: dict) -> bool:
    try:
        state = {"message_window": message_window, "history_memory": history_memory, "background": background}
        with APP_STATE_PATH.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=4)
        return True
    except Exception as exc:
        print(f"保存状态失败: {exc}")
        return False


def update_history_memory(user_id: str, history_memory: dict | None = None,
                          background: dict | None = None) -> bool:
    """更新指定用户的记忆和背景；省略的参数保留文件中的已有值。"""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("用户 ID 需要为非空字符串")
    with STATE_LOCK:
        mw, hm, bg = load_app_state()
        if history_memory is not None:
            hm[user_id] = history_memory
        if background is not None:
            bg[user_id] = background
        return _save_app_state(mw, hm, bg)


def update_history_message(user_id: str, messages: list[str]) -> bool:
    """保存指定用户最近四轮 user/AI 对话，保留文件中的记忆、背景和其他用户。"""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("用户 ID 需要为非空字符串")
    with STATE_LOCK:
        mw, hm, bg = load_app_state()
        mw[user_id] = list(messages[-4:])
        return _save_app_state(mw, hm, bg)
