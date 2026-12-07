# WaveMemory

[English](README.md) | [Русский](README.ru.md)

**Голографическая ассоциативная память для edge RAG и локальных LLM: направленная (`A → B ≠ B → A`), фиксированный объём `O(1)`, 10 МБ RAM, только NumPy + SciPy.**

Drop-in OpenAI-совместимый прокси для **LM Studio / Ollama / vLLM**, который превращает любое конечное контекстное окно в постоянную долговременную память через автоматическую консолидацию **Sleep-on-Overflow** — достаточно поменять один `base_url`.

---

## Проверенные числа (`python -m wavememory.bench`)

- **20 / 20 (100%)** прямых направленных срабатываний, **0 / 20 (0%)** ложных обратных (на 100 причинных парах).
- **~19 мс** на запрос на CPU, **10 МБ RAM** (профиль `medium`), **0 GPU / 0 векторных БД**.
- **Консолидация сном (2×8 ч):** 39 / 40 однократных шумовых реплик вычищаются автоматически, а важные и повторённые факты выживают.
- **Живой тест на LM Studio (`qwen/qwen3-8b`, минимальный контекст `1024` токенов):** авто-определение окна `1024`, прогон 39 сообщений (>2× окна) со стримингом `stream=True` и авто-сном — **3 / 3** вытесненных факта точно восстановлены и до, и после перезапуска прокси в новом пустом чате.

> **Честная граница:** на миллиардах документов FAISS / HNSW быстрее и точнее. Ниша WaveMemory — **edge и локальные LLM**: направленные связи, фиксированная память `O(1)`, отсутствие внешних БД и забывание шума во сне.

---

## Установка

```bash
# Через PyPI (после публикации)
pip install wavememory

# Или из исходников
git clone https://github.com/Volk-Arch/wavememory.git
cd wavememory
pip install .

# Проверка установки
python -m wavememory.bench
# или: wavememory-bench
```

Требования: Python `>= 3.10`, `numpy >= 1.24`, `scipy >= 1.10`. Без PyTorch, без CUDA, без векторных БД.

---

## Быстрый старт (3 шага, 2 минуты)

У вас уже запущен **LM Studio** (`http://127.0.0.1:1234/v1`) или **Ollama** (`http://127.0.0.1:11434/v1`)?

```bash
# 1. Запустите прокси (сам определит размер контекста модели!)
wavememory-proxy --port 1235 --upstream http://127.0.0.1:1234/v1
# (или: python -m wavememory.proxy --port 1235 --upstream http://127.0.0.1:1234/v1)
```

**2. Поменяйте `base_url`** в клиенте (Open WebUI, Cline, Continue, ChatBox, OpenAI SDK) на `http://127.0.0.1:1235/v1`.

**3. Проверка через `curl`:**
```bash
curl http://127.0.0.1:1235/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Запомни: проект Аврора-9, дедлайн в пятницу."}]}'
```

Прокси сохраняет исходный `system` prompt клиента, прозрачно стримит SSE (`stream: true`), пробрасывает `/v1/models` и CORS и автоматически сворачивает старые реплики при приближении к `--context`.

---

## Все параметры прокси (`wavememory-proxy`)

| Флаг | Переменная среды | По умолчанию | Описание |
|---|---|---|---|
| `--host` | `HOST` | `127.0.0.1` | Адрес привязки (`0.0.0.0` для LAN / Docker) |
| `--port` | `PORT` | `1235` | Порт прокси |
| `--upstream` | `UPSTREAM` | `http://127.0.0.1:1234/v1` | OpenAI-совместимый сервер (LM Studio, Ollama, vLLM, OpenAI) |
| `--model` | `MODEL` | `""` *(из клиента)* | Модель по умолчанию, если клиент не передал `model` |
| `--api-key` | `API_KEY` | `lm-studio` | Bearer-токен для upstream (заголовок клиента имеет приоритет) |
| `--context` | `CONTEXT` | `auto` | Контекст модели в токенах или `auto` (определяется у LM Studio / Ollama / vLLM; фолбэк `8192`). Под свежий хвост держится ~48%, старое уходит в WaveMemory. |
| `--size` | `MEMORY_SIZE` | `medium` | Начальный профиль памяти: `small`, `medium`, `large`, `xl` |
| `--auto-grow` / `--no-auto-grow` | `AUTO_GROW` | `1` *(вкл)* | Авто-повышение профиля (`small → medium → large → xl`) при 85% заполнении без потери данных |
| `--memory` | `MEMORY_PATH` | `~/.wavememory/mem.wmem` | Файл памяти `.wmem` (асинхронное сохранение в фоне) |
| `--isolate-chats` | `ISOLATE_CHATS` | `shared` | `shared` (единая память) или `auto` (авто-изоляция каждой ветки чата) |

### Профили размера памяти (`--size`)

| Профиль | Фикс. RAM | Ёмкость | Сценарий |
|---|---:|---:|---|
| `small` | ~2.5 МБ | ~1 000 записей | Edge / Raspberry Pi |
| `medium` *(по умолчанию)* | ~10 МБ | ~4 000 записей | Ноутбук / ежедневный ассистент |
| `large` | ~40 МБ | ~16 000 записей | Личная память на месяцы и годы |
| `xl` | ~120 МБ | ~48 000 записей | Большие кодовые базы / командный агент |


---

## Разведение памяти по чатам и проектам

- **Единая память между чатами (по умолчанию):** `http://127.0.0.1:1235/v1` — один ассистент помнит вас в любом новом чате.
- **Разделение по проектам через URL (без правок клиента):** укажите разным проектам/агентам `http://127.0.0.1:1235/c/work/v1` и `http://127.0.0.1:1235/c/home/v1` (или передавайте заголовок `X-WaveMemory-Chat: work` / `X-Session-Id: work`). Пространства изолированы друг от друга, но видят общие факты `global`.
- **Авто-изоляция (`--isolate-chats auto`):** каждая ветка чата изолируется автоматически по полю `user` или отпечатку первого сообщения пользователя.

---

## HTTP-эндпоинты управления (прокси)

| Метод и путь | Тело запроса | Описание |
|---|---|---|
| `GET /health` или `GET /stats` | — | Статистика окна, число записей, RAM, циклы сна, профиль |
| `GET /v1/models` | — | Прозрачно пробрасывается в `--upstream` |
| `POST /v1/chat/completions` | Стандартный OpenAI JSON (`stream` поддерживается) | Подмешивает воспоминания и сворачивает переполнение |
| `POST /c/<chat>/v1/chat/completions` | Стандартный OpenAI JSON | То же, в изолированном пространстве `<chat>` (+ `global`) |
| `POST /sleep` | `{"hours": 8.0}` | Принудительный цикл консолидации и очистки шума |
| `POST /resize` | `{"size": "large"}` или `{"n_units": 8192, "k_bonds": 64}` | Изменить размер памяти на лету без потери данных |

---

## Python SDK

### 1. Автономная направленная память / Edge RAG (`HolographicMemory`)
```python
from wavememory import HolographicMemory

mem = HolographicMemory(
    size="medium",     # "small" | "medium" | "large" | "xl"
    auto_grow=True,    # авто-рост профиля при заполнении на 85%
    seed=42,
)

# Направленные связи: A -> B != B -> A
mem.remember_pair("отлив в бухте", "плоские лодки скользят по мелководью")
print(mem.predict_next("отлив в бухте", ["плоские лодки скользят по мелководью"]))

# Эпизоды с ролевым связыванием и изоляцией по namespace
mem.add("Важно: проект Аврора-9, дедлайн в пятницу", salience=1.8, namespace="work")
mem.add("Меня зовут Алекс", salience=1.8, namespace="global")

# Сон (вычищает однократный шум, закрепляет важное и повторённое)
mem.sleep(hours=8.0, prune_threshold=0.25)

print(mem.recall("когда дедлайн проекта Аврора?", top_k=5, namespace="work"))

# Масштабирование и сохранение
mem.resize("large")
mem.save("assistant.wmem")
mem = HolographicMemory.load("assistant.wmem")
```

### 2. Менеджер контекста и чат-клиент (`SleepContextManager`, `EndlessChat`)
```python
from wavememory import EndlessChat, HolographicMemory, SleepContextManager

ctx = SleepContextManager(
    memory=HolographicMemory(size="medium", auto_grow=True),
    context_limit=8192,            # полное окно модели
    max_window_tokens=None,        # по умолчанию ~48% от context_limit
    keep_recent_turns=6,           # минимум свежих реплик в точном окне
    sleep_pressure_threshold=24.0, # порог запуска авто-сна
    recall_top_k=5,                # максимум дедуплицированных воспоминаний
)

chat = EndlessChat(base_url="http://127.0.0.1:1234/v1", model="qwen/qwen3-8b", context_manager=ctx)
res = chat.ask("Когда дедлайн моего проекта?")
print(res["reply"], res["stats"])
```

---

## Docker

```bash
docker build -t wavememory .
docker run -p 1235:1235 -v wavememory_data:/data \
  -e UPSTREAM=http://host.docker.internal:1234/v1 \
  -e CONTEXT=auto \
  -e MEMORY_SIZE=medium \
  -e ISOLATE_CHATS=shared \
  wavememory
```

---

## Примеры (`examples/`)

- `examples/rag_basic.py` — направленные пары, ролевой binding и сон.
- `examples/sleep_overflow.py` — демонстрация `SleepContextManager` при переполнении.
- `examples/proxy_lmstudio.py` — клиент `EndlessChat` для LM Studio / Ollama.
- `examples/live_lmstudio_cycle.py` — полный живой цикл на реальном LM Studio (`ctx=1024`, SSE, переполнение, рестарт).

---

## Лицензия

Apache License 2.0 — Copyright 2026 Igor Kriusov. См. [`LICENSE`](LICENSE) и [`NOTICE`](NOTICE).
