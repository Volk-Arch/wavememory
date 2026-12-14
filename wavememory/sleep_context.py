# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0 (the "License").
"""Sleep-on-Overflow менеджер контекста + drop-in клиент для локальных LLM (LM Studio / Ollama / OpenAI)."""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

from .embedder import OpenAIEmbedder
from .engine import HolographicMemory

_IMPORTANT_MARKERS = re.compile(
    r"\b(запомни|важно|пароль|ключ|проект|зовут|правило|всегда|никогда|дедлайн|адрес|remember|important|always|never|rule|deadline)\b",
    re.IGNORECASE,
)

# Конкретные факты (IP/версии, числа/порты, пути/URL, коды вроде ABC-123, snake_case идентификаторы)
_CONCRETE_FACT_RE = re.compile(
    r"(\b\d{1,3}(?:\.\d{1,3}){3}\b"          # IPv4
    r"|https?://\S+"                          # URL
    r"|\b[A-Za-zА-Яа-я]{2,}[-_]\d+\b"         # коды типа Aurora-9, ticket_42
    r"|\b[a-z]+_[a-z0-9_]+\b"                 # snake_case идентификаторы
    r"|(?:[A-Za-z]:\\|/)[\w./\\-]{3,}"        # пути к файлам
    r"|\b\d{2,}\b)"                           # числа / порты / даты
)

_CHATTER_RE = re.compile(
    r"^\s*(ок|окей|ok|okay|да|нет|yes|no|понял|понятно|ясно|спасибо|благодарю|супер|отлично|хорошо|круто|ага|угу|"
    r"thanks|thank you|got it|sure|cool|great|nice|lol|хаха)[.!?)\s]*$",
    re.IGNORECASE,
)


def estimate_salience(text: str) -> float:
    """Автоматическая оценка информационной важности реплики (без обязательного слова «запомни»):
      - `0.45` — короткая болтовня / подтверждение («ок», «спасибо», «got it») -> вычистится на 1-м сне;
      - `1.60` — явный маркер важности («запомни», «пароль», «правило», «дедлайн»);
      - `1.35` — конкретика без маркера (IP, порт, число, URL, путь, код, snake_case) -> защищена от 1-го сна;
      - `1.00` — обычная содержательная фраза -> живёт в эпизодическом буфере 2–3 сна.
    """
    s = (text or "").strip()
    if not s or _CHATTER_RE.match(s):
        return 0.45
    if _IMPORTANT_MARKERS.search(s):
        return 1.6
    if _CONCRETE_FACT_RE.search(s):
        return 1.35
    # Очень короткие реплики (1-2 слова) без конкретики — низкая информационная плотность
    if len(s.split()) <= 2 and len(s) < 18:
        return 0.55
    return 1.0

# Маркеры реляционного запроса («X, но для Y», «как X, только Y», «X вместо Y») — кандидаты на композицию.
# Намеренно не срабатывает на одиночные «для», «но», «только» в обычных вопросах.
_RELATIONAL_HINT = re.compile(
    r"("
    r"\bкак\b.{1,45}\b(но|только|а\s+не)\b"
    r"|,\s*\b(но|только)\b\s+(для\b|про\b|в\b|у\b|на\b|с\b|девоч|мальч|женщ|мужч|герман|япон|итал|испан|франц|staging|prod|payment|auth|postgres|redis)"
    r"|\b(но|только)\s+для\b"
    r"|\bвместо\b"
    r"|\bа\s+не\b"
    r"|\binstead\s+of\b"
    r"|\bbut\s+for\b"
    r"|\brather\s+than\b"
    r"|\blike\b.{1,40}\b(but|only|for)\b"
    r"|\bfor\b.{1,30}\binstead\b"
    r")",
    re.IGNORECASE,
)


def _looks_relational(text: str) -> bool:
    return bool(_RELATIONAL_HINT.search(text or ""))


def estimate_tokens(text: Any) -> int:
    """Точная быстрая оценка числа токенов для BPE (ASCII ~3.6 симв/токен, кириллица/CJK ~1.5 симв/токен)."""
    if isinstance(text, list):
        text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
    s = str(text or "")
    if not s:
        return 1
    ascii_cnt = sum(1 for ch in s if ord(ch) < 128)
    non_ascii = len(s) - ascii_cnt
    return max(1, int(ascii_cnt / 3.6 + non_ascii / 1.5 + 0.99))


def _msg_text(msg: dict[str, Any]) -> str:
    c = msg.get("content", "")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()
    return str(c or "").strip()


DEFAULT_UPSTREAMS: tuple[tuple[str, str], ...] = (
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("vLLM", "http://127.0.0.1:8000/v1"),
)


def probe_local_upstream(
    candidates: tuple[tuple[str, str], ...] = DEFAULT_UPSTREAMS,
    api_key: str = "",
    timeout: float = 0.5,
) -> tuple[str | None, str]:
    """Быстро и параллельно проверяет стандартные локальные серверы (LM Studio :1234 -> Ollama :11434 -> vLLM :8000).
    Возвращает `(url, label)` или `(None, '')`, если ни один сервер ещё не запущен (всегда <= timeout)."""
    import concurrent.futures
    import socket
    from urllib.parse import urlparse

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def _check_one(item: tuple[str, str]) -> tuple[str | None, str]:
        label, url = item
        up = url.rstrip("/")
        p = urlparse(up)
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if p.scheme == "https" else 80)
        try:
            with socket.create_connection((host, port), timeout=min(0.25, timeout)):
                pass
        except OSError:
            return None, ""
        root = up[:-3] if up.endswith("/v1") else up
        for probe_url in (f"{up}/models", f"{root}/api/tags"):
            try:
                req = urllib.request.Request(probe_url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if 200 <= resp.status < 300:
                        return up, label
            except Exception:
                continue
        return None, ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates)) as ex:
        results = list(ex.map(_check_one, candidates))
    for url, label in results:
        if url:
            return url, label
    return None, ""


def _tcp_open(url: str, timeout: float = 0.25) -> bool:
    import socket
    from urllib.parse import urlparse
    p = urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_chat_model(upstream: str, api_key: str = "", timeout: float = 3.0) -> str:
    """Находит загруженную chat-модель (не эмбеддер) на upstream-сервере."""
    up = upstream.rstrip("/")
    if not _tcp_open(up, timeout=min(0.3, timeout)):
        return ""
    root = up[:-3] if up.endswith("/v1") else up
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    models = []
    for murl in (f"{root}/api/v0/models", f"{up}/models"):
        try:
            with urllib.request.urlopen(urllib.request.Request(murl, headers=headers), timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            models = data.get("data") or data.get("models") or []
            if models:
                break
        except Exception:
            continue
    emb_kw = ("embed", "nomic", "bge", "e5", "minilm", "mxbai", "gte")
    # 1) Сначала загруженные модели (LM Studio state == "loaded")
    for want_loaded in (True, False):
        for m in models:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or m.get("name") or "")
            typ = str(m.get("type", "")).lower()
            state = str(m.get("state", "")).lower()
            if want_loaded and state and state != "loaded":
                continue
            if mid and typ != "embeddings" and not any(k in mid.lower() for k in emb_kw):
                return mid
    return ""


def detect_upstream_context(upstream: str, api_key: str = "", timeout: float = 3.0) -> int | None:
    """Автоматически определяет размер контекстного окна модели у LM Studio / Ollama / vLLM / OpenAI.
    Возвращает число токенов (напр. 8192, 32768) или None, если сервер не сообщает метаданные."""
    up = upstream.rstrip("/")
    if not _tcp_open(up, timeout=min(0.3, timeout)):
        return None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    # 1) LM Studio / vLLM / OpenAI-compatible: GET /v1/models (и LM Studio /api/v0/models)
    root = up[:-3] if up.endswith("/v1") else up
    for url in (f"{root}/api/v0/models", f"{up}/models"):
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in (data.get("data") or data.get("models") or []):
                if not isinstance(item, dict):
                    continue
                for key in ("loaded_context_length", "max_context_length", "context_length", "max_model_len", "n_ctx"):
                    v = item.get(key)
                    if isinstance(v, (int, float)) and int(v) >= 512:
                        return int(v)
        except Exception:
            pass
    # 2) Ollama: GET /api/ps -> POST /api/show
    try:
        with urllib.request.urlopen(f"{root}/api/ps", timeout=timeout) as resp:
            ps = json.loads(resp.read().decode("utf-8"))
        models = ps.get("models") or []
        if models and isinstance(models[0], dict):
            v = models[0].get("context_length")
            if isinstance(v, (int, float)) and int(v) >= 512:
                return int(v)
            mname = models[0].get("name") or models[0].get("model")
            if mname:
                req = urllib.request.Request(
                    f"{root}/api/show",
                    data=json.dumps({"name": mname}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as r2:
                    info = json.loads(r2.read().decode("utf-8"))
                mi = info.get("model_info") or {}
                for k, v in mi.items():
                    if k.endswith(".context_length") and isinstance(v, (int, float)) and int(v) >= 512:
                        return int(v)
    except Exception:
        pass
    return None


class SleepContextManager:
    """Менеджер бесконечного диалога (Sleep-on-Overflow): точное свежее окно + 10D голографическая память O(1)."""

    def __init__(
        self,
        memory: HolographicMemory,
        system_prompt: str = "You are a helpful assistant with long-term memory. Use facts from [Long-Term Memory] when relevant.",
        context_limit: int = 8192,
        max_window_tokens: int | None = None,
        keep_recent_turns: int = 6,
        sleep_pressure_threshold: float = 24.0,
        recall_top_k: int = 5,
        auto_chunk_tokens: int = 280,
        relational_decomposer: Any = None,
    ):
        if memory is None:
            raise ValueError("SleepContextManager requires a HolographicMemory instance (with an embedder).")
        self.memory = memory
        # Опциональный разложитель реляционных запросов в композицию (positive/negative).
        # Callable: query -> {"positive":[...],"negative":[...]} | {"query":...} | None.
        self.relational_decomposer = relational_decomposer
        self.system_prompt = str(system_prompt)
        self.context_limit = max(256, int(context_limit))
        # По умолчанию держим ~48% окна модели под точный свежий KV-хвост — остальное идёт на
        # системный промпт, блок [Long-Term Memory] и генерацию ответа (защищает от OOM/обрезки на 1024 ctx!).
        self.max_window_tokens = (
            max(128, int(max_window_tokens)) if max_window_tokens is not None
            else max(192, int(self.context_limit * 0.48))
        )
        self.keep_recent_turns = int(keep_recent_turns)
        self.sleep_pressure_threshold = float(sleep_pressure_threshold)
        self.recall_top_k = int(recall_top_k)
        self.auto_chunk_tokens = max(80, int(auto_chunk_tokens))
        self.window: list[dict[str, str]] = []
        self._seen_fingerprints: set[str] = set()
        self.evicted_count = 0
        self.auto_sleeps = 0

    def update_context_limit(self, new_limit: int) -> None:
        """Плавно обновляет размер контекста, если пользователь переключил модель в LM Studio / Ollama."""
        nl = max(256, int(new_limit))
        if nl != self.context_limit:
            self.context_limit = nl
            self.max_window_tokens = max(192, int(self.context_limit * 0.48))

    def window_tokens(self) -> int:
        return sum(estimate_tokens(m.get("content", "")) + 4 for m in self.window)

    def _store_episode(self, role: str, text: str, salience: float, namespace: str = "default") -> int:
        """Сохраняет реплику в память; если это длинный документ/лог/файл (> auto_chunk_tokens),
        автоматически режет его на направленную цепь чанков `chunk[i] -> chunk[i+1]`."""
        if estimate_tokens(text) > self.auto_chunk_tokens:
            ids = self.memory.add_document(
                text,
                source=f"{role}",
                role=role,
                salience=salience,
                namespace=namespace,
                chunk_tokens=min(220, self.auto_chunk_tokens),
                overlap_tokens=36,
            )
            return len(ids)
        self.memory.add(f"[{role}] {text}", role=role, salience=salience, namespace=namespace)
        return 1

    def push(self, role: str, content: str, salience: float | None = None) -> dict[str, Any]:
        """Добавляет реплику в свежее окно; при переполнении вытесняет старые в кристалл (+ авто-сон)."""
        content = (content or "").strip()
        if not content:
            return {"evicted": 0, "slept": False}
        self.window.append({"role": str(role), "content": content})
        sal = estimate_salience(content) if salience is None else float(salience)
        if sal > 1.2:
            self._store_episode(role, content, salience=sal)

        evicted = 0
        while self.window_tokens() > self.max_window_tokens and len(self.window) > self.keep_recent_turns:
            old = self.window.pop(0)
            old_text = old.get("content", "").strip()
            if old_text:
                old_sal = estimate_salience(old_text)
                self._store_episode(old["role"], old_text, salience=old_sal)
                evicted += 1
                self.evicted_count += 1

        slept = False
        if self.memory._pressure >= self.sleep_pressure_threshold:
            self.memory.sleep(hours=8.0)
            self.auto_sleeps += 1
            slept = True
        return {"evicted": evicted, "slept": slept, "window_tokens": self.window_tokens()}

    def build_messages(self, user_query: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        """Собирает messages для LLM: `[system + волновые воспоминания] + [свежее окно]`."""
        recalled = self.memory.recall(user_query, top_k=self.recall_top_k)
        sys_text = self.system_prompt
        if recalled:
            mem_lines = "\n".join(f"- {r['text']} (score={r['score']})" for r in recalled)
            sys_text = f"{sys_text}\n\n[Долговременная память WaveMemory]:\n{mem_lines}"
        msgs = [{"role": "system", "content": sys_text}]
        msgs.extend(self.window)
        if not self.window or self.window[-1].get("content") != user_query:
            msgs.append({"role": "user", "content": user_query})
        return msgs, recalled

    def _archive_message(self, role: str, content: str, salience: float | None = None, namespace: str = "default") -> bool:
        """Архивирует сообщение в голографическую память без дублирования в пределах `namespace`."""
        text = (content or "").strip()
        if not text:
            return False
        ns = str(namespace or "default")
        fp = f"{ns}:{role}:{text}"
        if fp in self._seen_fingerprints:
            return False
        self._seen_fingerprints.add(fp)
        sal = estimate_salience(text) if salience is None else float(salience)
        self._store_episode(role, text, salience=sal, namespace=ns)
        self.evicted_count += 1
        return True

    def _maybe_sleep(self) -> bool:
        if self.memory._pressure >= self.sleep_pressure_threshold:
            self.memory.sleep(hours=8.0)
            self.auto_sleeps += 1
            return True
        return False

    def prepare_messages(
        self,
        client_messages: list[dict[str, Any]],
        namespace: str | None = None,
        include_global: bool = True,
        inject_memory: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Прозрачный режим для прокси (OpenAI-клиенты шлют всю историю + свой system prompt целиком):
          1. Сохраняет исходный `system` prompt клиента.
          2. Изолирует память по чатам (`namespace` — по URL `/c/<chat>/v1`, заголовку `X-WaveMemory-Chat`,
             либо по `user` полю; при `namespace=None` — единая общая память `global`).
          3. При переполнении `max_window_tokens` сворачивает старый префикс в `HolographicMemory` (+ авто-сон).
          4. При `inject_memory=True` дописывает дедуплицированный блок `[Long-Term Memory]`."""
        ns_store = str(namespace) if namespace else "global"
        sys_msgs = [dict(m) for m in client_messages if m.get("role") == "system"]
        conv = [dict(m) for m in client_messages if m.get("role") != "system"]
        if not conv:
            return list(client_messages), [], {"evicted": 0, "slept": False, "namespace": ns_store}

        for m in conv:
            txt = _msg_text(m)
            if txt:
                auto_sal = estimate_salience(txt)
                if auto_sal >= 1.3:
                    self._archive_message(str(m.get("role", "user")), txt, salience=auto_sal, namespace=ns_store)

        sys_toks = sum(estimate_tokens(_msg_text(m)) + 4 for m in sys_msgs)
        budget = max(128, self.max_window_tokens - min(sys_toks, self.max_window_tokens // 3))
        evicted = 0
        kept = list(conv)
        while len(kept) > self.keep_recent_turns and sum(estimate_tokens(_msg_text(m)) + 4 for m in kept) > budget:
            old = kept.pop(0)
            if self._archive_message(str(old.get("role", "user")), _msg_text(old), namespace=ns_store):
                evicted += 1
        slept = self._maybe_sleep()

        user_query = next((_msg_text(m) for m in reversed(kept) if m.get("role") == "user"), "")
        kept_texts = {_msg_text(m) for m in kept}
        raw_rec = []
        if inject_memory and user_query:
            comp = None
            if self.relational_decomposer is not None and _looks_relational(user_query):
                try:
                    d = self.relational_decomposer(user_query)
                    if isinstance(d, dict) and (d.get("positive") or d.get("negative")):
                        comp = d
                except Exception:
                    comp = None
            if comp:
                raw_rec = self.memory.recall(
                    positive=comp.get("positive") or [],
                    negative=comp.get("negative") or [],
                    top_k=self.recall_top_k * 3,
                    namespace=namespace,
                    include_global=include_global,
                )
            else:
                raw_rec = self.memory.recall(
                    user_query,
                    top_k=self.recall_top_k * 3,
                    namespace=namespace,
                    include_global=include_global,
                )
        recalled: list[dict[str, Any]] = []
        rec_waves: list[Any] = []
        for r in raw_rec:
            if any(kt and kt in r["text"] for kt in kept_texts):
                continue
            # Дедупликация по лексической волне (чтобы не схлопывать разные факты на одном языке
            # вроде «проект Аврора» и «кот Пиксель» из-за общего языкового смещения эмбеддера!)
            w = self.memory._lexical_wave(r["text"], role_weight=0.25)
            if any(float((w.conj() @ rw).real / self.memory.n) > 0.55 for rw in rec_waves):
                continue
            recalled.append(r)
            rec_waves.append(w)
            if len(recalled) >= self.recall_top_k:
                break

        out: list[dict[str, Any]] = []
        if recalled:
            mem_block = "\n\n[Long-Term Memory — WaveMemory]:\n" + "\n".join(
                f"- {r['text']} (score={r['score']})" for r in recalled
            )
            if sys_msgs:
                sys_msgs[0]["content"] = (_msg_text(sys_msgs[0]) + mem_block).strip()
            else:
                sys_msgs = [{"role": "system", "content": self.system_prompt + mem_block}]
        out.extend(sys_msgs)
        out.extend(kept)
        return out, recalled, {"evicted": evicted, "slept": slept, "kept_turns": len(kept), "namespace": ns_store, "context_limit": self.context_limit}

    def stats(self) -> dict[str, Any]:
        return {
            "context_limit": self.context_limit,
            "max_window_tokens": self.max_window_tokens,
            "window_turns": len(self.window),
            "window_tokens": self.window_tokens(),
            "evicted_to_memory": self.evicted_count,
            "auto_sleeps": self.auto_sleeps,
            **self.memory.stats(),
        }


class EndlessChat:
    """Drop-in чат поверх любого OpenAI-совместимого API (LM Studio / Ollama / vLLM) с вечной памятью."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "qwen/qwen3-8b",
        api_key: str = "lm-studio",
        context_manager: SleepContextManager | None = None,
        embed_url: str | None = None,
        embed_model: str = "auto",
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        if context_manager is not None:
            self.ctx = context_manager
        else:
            emb = OpenAIEmbedder(base_url=embed_url or self.base_url, model=embed_model, api_key=api_key)
            self.ctx = SleepContextManager(memory=HolographicMemory(embedder=emb))
        self.timeout = float(timeout)

    def ask(self, user_text: str, temperature: float = 0.3, max_tokens: int = 384) -> dict[str, Any]:
        self.ctx.push("user", user_text)
        messages, recalled = self.ctx.build_messages(user_text)
        payload = {"model": self.model, "messages": messages, "temperature": float(temperature), "max_tokens": int(max_tokens)}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        reply = body["choices"][0]["message"]["content"]
        reply_clean = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
        self.ctx.push("assistant", reply_clean)
        return {"reply": reply_clean, "recalled": recalled, "stats": self.ctx.stats()}
