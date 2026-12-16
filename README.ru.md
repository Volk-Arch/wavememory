# WaveMemory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250708.svg)](https://doi.org/10.5281/zenodo.25250708)
[![PyPI](https://img.shields.io/pypi/v/wavememory)](https://pypi.org/project/wavememory/)
![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)

[English](https://github.com/Volk-Arch/wavememory/blob/main/README.md) | [Русский](https://github.com/Volk-Arch/wavememory/blob/main/README.ru.md)

**Самоконсолидирующаяся голографическая память для AI-агентов и локальных LLM — MCP-сервер (`remember` + `recall`), Agent Skill и OpenAI-прокси со встроенным многоязычным ONNX-эмбеддером, направленными связями (`A → B ≠ B → A`), «дежавю» и авто-сном.**

Работает «из коробки» с **Claude Desktop, Claude Code, Cursor, Windsurf, Cline**, а также **LM Studio / Ollama / vLLM** — без Docker, без векторных БД и без API-ключей.

---

## MCP-сервер + Agent Skill (рекомендуемый старт за 1 минуту)

Установите пакет:

```bash
pip install wavememory
```

Добавьте в конфиг MCP (**Claude Desktop / Claude Code / Cursor / Cline**):

```json
{
  "mcpServers": {
    "wavememory": {
      "command": "wavememory-mcp"
    }
  }
}
```

Готово. По умолчанию `wavememory-mcp` включает всё сам:
- **Всего 2 чистых инструмента** — `remember(text, cause=..., importance=..., namespace=...)` и `recall(query, between=..., exclude=..., top_k=...)` — плюс пассивный ресурс `wavememory://status`.
- **Встроенный многоязычный ONNX-эмбеддер** (`fastembed`, 50+ языков на CPU, без PyTorch и API-ключей) — либо автоматически подхватит ваш запущенный LM Studio / Ollama, если он уже открыт.
- **Профиль `xl` по умолчанию** (~120 МБ RAM, ~65 000 записей, кэш 10D-решётки на диске) + авто-разделение по имени проекта (`--namespace auto` по корню git / папке) при сохранении видимости общих `global`-фактов.
- **Вся физика работает автоматом:** нарезка длинных текстов в направленные цепи чанков, 2-шаговая волновая транзитивность (`A → B → C`), пересечение двух облаков (`between=["A", "B"]`), вычитание якоря (`exclude=["X"]`), реконсолидация при припоминании, «дежавю» при переучивании, сон Benna–Fusi и фоновое сохранение в `~/.wavememory/mcp.wmem`.

### Установка Agent Skill (опционально — базовые инструкции уже вшиты в MCP)

Даже без отдельного файла скилла `wavememory-mcp` сам передаёт агенту встроенные MCP `instructions`. Чтобы закрепить полный рабочий цикл, установите скилл одной командой:

```bash
npx skills add Volk-Arch/wavememory
```

Или скопируйте [`skills/wavememory/SKILL.md`](https://github.com/Volk-Arch/wavememory/blob/main/skills/wavememory/SKILL.md) вручную:
- **Claude Code:** `~/.claude/skills/wavememory/SKILL.md` (или `.claude/skills/wavememory/SKILL.md` в проекте)
- **Cline:** `~/.cline/skills/wavememory/SKILL.md` (или `.clinerules/wavememory.md`)
- **Cursor:** `.cursor/rules/wavememory.mdc`
- **Claude Desktop:** вставьте в *Project Instructions* (или просто полагайтесь на встроенные MCP `instructions`)

---

## Проверенные числа (`python -m wavememory.bench`)

- **20 / 20 (100%)** прямых направленных срабатываний, **0 / 20 (0%)** ложных обратных (на 100 причинных парах).
- **Перефразировки и кросс-язык (`nomic-embed-text-v2-moe`):** **10/16 top-1, 13/16 top-3 (81.2%)** на жёстких RU/EN/кросс-языковых перефразировках (было 2/16 без эмбеддера), с полным сохранением ролевого связывания («кот догнал лису» ≠ «лиса догнала кота»).
- **10 МБ RAM** (профиль `medium`), **0 векторных БД**, **только NumPy + SciPy** (вызывает `/v1/embeddings` вашего LM Studio / Ollama через стандартный `urllib`).
- **Консолидация сном (2×8 ч) и «дежавю» (экономия при переучивании):** 40 / 40 однократных шумовых реплик вычищаются автоматически, а важные и повторённые факты выживают — и находятся даже по перефразировке без общих слов (`lighthouse launch code` ← `"secret password for the coastal tower"`). Если обычная фраза вымылась из `_items` спустя 4 сна (32 ч), но позже встретилась снова, глубокие слои голограммы (`M_assoc[1..4]`) узнают её по `z_score ≥ 3.5` (**AUROC = 1.0000** на `nomic-embed-text-v2-moe`: 15/15 точных + 5/5 перефразировок, 0/15 ложных) и автоматически присваивают `hits = 2`.
- **Живой тест на LM Studio (`qwen/qwen3-8b`, минимальный контекст `1024` токенов):** авто-определение окна `1024`, прогон 39 сообщений (>2× окна) со стримингом `stream=True` и авто-сном — **3 / 3** вытесненных факта точно восстановлены и до, и после перезапуска прокси в новом пустом чате.

> **Честная граница:** на миллиардах документов FAISS / HNSW быстрее и точнее. Ниша WaveMemory — **edge и локальные LLM**: направленные связи, фиксированная память `O(1)`, отсутствие внешних БД и забывание шума во сне.

---

## Установка

```bash
# Через PyPI
pip install wavememory

# Или из исходников
git clone https://github.com/Volk-Arch/wavememory.git
cd wavememory
pip install .

# Проверка установки
python -m wavememory.bench
# или: wavememory-bench

# Интерактивная песочница для общения напрямую с памятью (БЕЗ LLM, работает и офлайн!)
wavememory-shell --offline
# или с локальным эмбеддером LM Studio / Ollama: wavememory-shell
```

Требования: Python `>= 3.10` (`numpy`, `scipy`, `fastembed`, `mcp` ставятся автоматически при `pip install wavememory`). Без PyTorch, Docker и векторных БД. При желании можно подключить внешний LM Studio / Ollama / OpenAI через `--embed-url` или передать свою функцию `embedder(texts) -> np.ndarray`.

---

## Быстрый старт (3 шага, 2 минуты)

У вас уже запущен **LM Studio** (`http://127.0.0.1:1234/v1` с чат-моделью + эмбеддером вроде `nomic-embed-text`) или **Ollama** (`http://127.0.0.1:11434/v1`)?

```bash
# 1. Запустите прокси ВООБЩЕ БЕЗ ФЛАГОВ — сам найдёт LM Studio / Ollama / vLLM,
#    контекст, эмбеддер и авто-композицию (стартует лениво, даже если запустить раньше LM Studio!)
wavememory-proxy
# (или укажите адрес явно: wavememory-proxy --port 1235 --upstream http://127.0.0.1:1234/v1)
```

**2. Поменяйте `base_url`** в клиенте (Open WebUI, Cline, Continue, ChatBox, OpenAI SDK) на `http://127.0.0.1:1235/v1`.

**3. Проверка через `curl`:**
```bash
curl http://127.0.0.1:1235/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Запомни: проект Аврора-9, дедлайн в пятницу."}]}'
```

Прокси сохраняет исходный `system` prompt клиента, прозрачно стримит SSE (`stream: true`), пробрасывает `/v1/models` и CORS и автоматически сворачивает старые реплики при приближении к `--context`. Память сама загружается при запуске и асинхронно сохраняется в `~/.wavememory/mem.wmem` — вручную ничего сохранять и подгружать не нужно.

### Проверка в терминале (без сторонних приложений)

Можно протестировать долговременную память сразу в консоли, не настраивая Open WebUI / Cline / ChatBox:

1. **Окно 1** — запустите LM Studio или Ollama, затем прокси:
   ```bash
   wavememory-proxy --port 1235 --upstream http://127.0.0.1:1234/v1
   ```
2. **Окно 2** — запустите мини-чат (работает в Windows PowerShell, Linux и macOS без доп. пакетов):
   ```bash
   python -c "
   import json, urllib.request
   m = json.loads(urllib.request.urlopen('http://127.0.0.1:1235/v1/models').read().decode())['data'][0]['id']
   msgs = []
   print(f'Чат через WaveMemory [{m}] (:new — очистить историю чата, :stats — статистика, :q — выход)')
   while True:
       u = input('\nТы> ').strip()
       if not u or u == ':q': break
       if u == ':new':
           msgs = []; print('--- Контекст чата очищен (память WaveMemory осталась!) ---'); continue
       if u == ':stats':
           print(urllib.request.urlopen('http://127.0.0.1:1235/stats').read().decode()); continue
       msgs.append({'role': 'user', 'content': u})
       req = urllib.request.Request('http://127.0.0.1:1235/v1/chat/completions',
           data=json.dumps({'model': m, 'messages': msgs}).encode(),
           headers={'Content-Type': 'application/json'})
       with urllib.request.urlopen(req, timeout=180) as r:
           ans = json.loads(r.read().decode())['choices'][0]['message']['content']
       msgs.append({'role': 'assistant', 'content': ans})
       print(f'\nLLM> {ans}')
   "
   ```
3. **Как убедиться, что память работает:**
   - Сообщите факт: `Запомни: код запуска маяка — аметист-742.`
   - Введите `:new` — история сообщений очистится (как будто вы открыли новый пустой чат).
   - Спросите: `Какой код запуска маяка?` — WaveMemory поднимет факт из волновой памяти и модель ответит верно.
   - Можно даже остановить и перезапустить `wavememory-proxy` — файл `~/.wavememory/mem.wmem` подгрузится автоматически, и модель всё равно вспомнит.

---

## Как устроены память, сон и «дежавю»

WaveMemory соединяет два связанных слоя: **голографические матрицы 10D-кристалла фиксированного размера** `M_dir` и `M_assoc` формы `(5, N, K)` (5-ступенчатый каскад сосудов Benna–Fusi, `O(1)` RAM) и **каталог живых эпизодов** (`_items`).

```text
[1. Вход текста]  (реплика диалога / факт / чанк документа)
       │
       ▼
[2. estimate_salience()]  (в SleepContextManager / wavememory-shell)
       │  • "ок", "спасибо", "got it"    → sal = 0.45  (болтовня)
       │  • обычная содержательная фраза → sal = 1.00  (эпизодический буфер)
       │  • IP / порт / путь / код / ID  → sal = 1.35  (конкретный факт)
       │  • "запомни / пароль / правило" → sal = 1.60  (явно важное)
       ▼
[3. mem.add(text, salience)]
       ├─► (А) Совпало с ЖИВОЙ записью в _items (sim > 0.90 и role > 0.92)?
       │         └─► hits += 1, strength += sal, подпитка M_assoc[0]
       │
       └─► (Б) В живых _items нет → проверка ДЕЖАВЮ по глубоким слоям M_assoc[1..4]:
                 z_score = (fam(z) − μ_bg) / σ_bg   (калибровка по 12 нуль-зондам)
                 • если _sleep_cycles > 0 и z_score ≥ 3.5:
                     DEJA VU!  → hits = 2, strength = 1.35 · sal, meta["deja_vu"] = True
                     (запись сразу защищена от следующего сна!)
                 • иначе:
                     новое     → hits = 1, strength = sal
                 └─► запись ТОЛЬКО в быстрый уровень 0: M_assoc[0] += Δ,  M_dir[0] += Δ
                 └─► добавление в каталог _items,  _pressure += sal
       │
       ▼
[4. mem.recall(query)]  (во время диалога)
       ├─► Чтение взвешенной суммы _tot = Σ C_i · M[i]  (C = [1, 2, 4, 8, 16]):
       │     гибрид = 0.40·волна + 0.35·эмб + 0.25·роли
       │            + 0.35·M_assoc + 0.25·M_dir[1+2 шаг] + 0.40·bridge
       └─► РЕКОНСОЛИДАЦИЯ (при score ≥ 0.42):
             hits += 1, strength += 0.35, мягкая подпитка M_assoc[0] (+0.25)
             (востребованный факт из буфера переходит в долговременную защиту!)
       │
       ▼
[5. mem.sleep(hours=8)]  (авто при _pressure ≥ 24.0 или вручную)
       ├─► (1) Точная диффузия Benna–Fusi: M_dir, M_assoc = expm(M · Δt) @ stack
       │         • сигнал перетекает вглубь: 0 (~1 мин) → 1 (~8 мин) → 2 (~1 ч) → 3 (~8.5 ч) → 4 (~2.8 сут)
       │         • через 8 ч в голограмме сохраняется 98.4% энергии, через 72 ч — 64.2%
       ├─► (2) Пересборка _dir_tot, _assoc_tot = Σ C_i · M[i] и сброс кэша фона
       ├─► (3) Трёхуровневая чистка каталога _items:
       │         • болтовня (sal ≤ 0.65, hits = 1) → ×0.10 → УДАЛЯЕТСЯ на 1-м сне
       │         • буфер    (sal = 1.00, hits = 1) → ×0.58 → переживает 2–3 сна, затем
       │             уходит из _items (но тень остаётся в M_assoc[1..4] для ДЕЖАВЮ!)
       │         • важное / повторённое (sal ≥ 1.3 или hits ≥ 2) → ЗАЩИЩЕНО
       └─► (4) _sleep_cycles += 1,  _pressure = 0.0
```

**Зачем 5 уровней (`C = [1, 2, 4, 8, 16]`, проводимости `g_i = 4^(−i) / 60 с`):**
- **Уровень 0 (~1 мин)** — единственный вход записи во время бодрствования (`stack[0] += Δ`).
- **Уровни 1–4 (~8 мин → ~1 ч → ~8.5 ч → ~2.8 сут)** заполняются только через диффузию `expm(M · Δt)` во время `sleep()` и имеют растущий вес при чтении (`×2` … `×16`). Сток наружу стоит на последнем 4-м сосуде, а не на 0-м: поэтому однократный мусор вычищается из `_items`, а важное и повторённое уходит вглубь и даже самовосстанавливает быстрый слой после всплесков шума.
- Метод `mem.familiarity(text)` (или команда `:fam <текст>` в `wavememory-shell`) показывает резонанс по всем 5 уровням голограммы, калиброванный `z_score` и флаг `deja_vu` напрямую.

---

## Все параметры прокси (`wavememory-proxy`)

| Флаг | Переменная среды | По умолчанию | Описание |
|---|---|---|---|
| `--host` | `HOST` | `127.0.0.1` | Адрес привязки (`0.0.0.0` для LAN / Docker) |
| `--port` | `PORT` | `1235` | Порт прокси |
| `--upstream` | `UPSTREAM` | `auto` | OpenAI-совместимый сервер или `auto` (сам находит LM Studio `:1234` → Ollama `:11434` → vLLM `:8000`; стартует лениво, даже если сервер открыть позже) |
| `--embed-url` | `EMBED_URL` | `local` | Встроенный многоязычный ONNX-эмбеддер (`local`, всегда стабилен), явный `http://.../v1` (LM Studio / Ollama / OpenAI) или `auto` |
| `--embed-model` | `EMBED_MODEL` | `auto` | ID модели эмбеддингов (`auto` берёт встроенный MiniLM для `local` или находит загруженную модель по явному URL) |
| `--embed-api-key` | `EMBED_API_KEY` | *как `--api-key`* | Bearer-токен для `--embed-url`, если он отделён от `--upstream` |
| `--model` | `MODEL` | `""` *(из клиента)* | Модель по умолчанию, если клиент не передал `model` |
| `--api-key` | `API_KEY` | `lm-studio` | Bearer-токен для upstream (заголовок клиента имеет приоритет) |
| `--context` | `CONTEXT` | `auto` | Контекст модели в токенах или `auto` (определяется у LM Studio / Ollama / vLLM; фолбэк `8192`). Под свежий хвост по умолчанию идёт около половины окна (`max_window_tokens` в SDK), старое уходит в WaveMemory. |
| `--size` | `MEMORY_SIZE` | `xl` | Начальный профиль памяти для прокси/MCP (`xl` ~120 МБ; в Python SDK по умолчанию `medium` ~10 МБ) |
| `--auto-grow` / `--no-auto-grow` | `AUTO_GROW` | `1` *(вкл)* | Авто-повышение профиля (`small → medium → large → xl`) при заполнении около 85% ёмкости (встроенный порог запаса) без потери данных |
| `--memory` | `MEMORY_PATH` | `~/.wavememory/mem.wmem` | Файл памяти `.wmem` (асинхронное сохранение в фоне) |
| `--isolate-chats` | `ISOLATE_CHATS` | `shared` | `shared` (единая память) или `auto` (авто-изоляция каждой ветки чата) |
| `--visibility-gate` | `VISIBILITY_GATE` | `0.0` *(выкл)* | Опциональный порог видности по `top-2` логитам в `(0, 1)` (напр. `0.95`) для Adaptive RAG: пропускает память при уверенном ответе (`V_min = 1 - exp(-(z1 - z2))`), подключает WaveMemory при сомнении (без `stream`) |
| `--fallback-upstream` | `FALLBACK_UPSTREAM` | `""` | Опциональный URL более сильной модели для эскалации, если `V_min` остаётся ниже порога после памяти |
| `--fallback-model` | `FALLBACK_MODEL` | `""` | Опциональный ID более сильной модели для эскалации при провале `V_min` |
| `--compose-relational` / `--no-compose-relational` | `COMPOSE_RELATIONAL` | `1` *(вкл)* | Автоматически раскладывать реляционные вопросы («X, но для Y») в композиционный `recall(positive, negative)` через chat-модель (нулевые накладные расходы на обычных вопросах) |
| `--compose-model` | `COMPOSE_MODEL` | `""` *(авто)* | ID chat-модели для `--compose-relational` (автодетект загруженной chat-модели, если не задан) |

### Профили размера памяти (`--size`)

| Профиль | Фикс. RAM | Ёмкость | Сценарий |
|---|---:|---:|---|
| `small` | ~2.5 МБ | ~1 000 записей | Edge / Raspberry Pi |
| `medium` *(по умолчанию)* | ~10 МБ | ~4 000 записей | Ноутбук / ежедневный ассистент |
| `large` | ~40 МБ | ~16 000 записей | Личная память на месяцы и годы |
| `xl` | ~120 МБ | ~48 000 записей | Большие кодовые базы / командный агент |

> Нужно ещё больше? Измените размер на лету через `POST /resize` (`{"n_units": 32768, "k_bonds": 128}`) или разделите проекты по отдельным файлам с `--memory work.wmem`.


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

### 1. Автономная семантическая + направленная память (`HolographicMemory`)
```python
from wavememory import HolographicMemory, OpenAIEmbedder

# Единый чистый путь: передайте OpenAIEmbedder (LM Studio / Ollama / OpenAI)
# или любую свою функцию `embedder(texts: list[str]) -> np.ndarray`.
emb = OpenAIEmbedder("http://127.0.0.1:1234/v1")  # сам находит загруженный эмбеддер

mem = HolographicMemory(
    embedder=emb,      # обязательно: гибридное семантическое + волновое кодирование
    size="medium",     # "small" | "medium" | "large" | "xl"
    auto_grow=True,    # авто-рост профиля при заполнении около 85%
    seed=42,
)

# Направленные связи: A -> B != B -> A (и волновая транзитивность на 2–3 шага через steps=2)
mem.remember_pair("отлив в бухте", "плоские лодки скользят по мелководью")
mem.remember_pair("плоские лодки скользят по мелководью", "сольники добираются до дальнего рифа")
print(mem.predict_next("отлив в бухте", ["плоские лодки скользят по мелководью"]))
print(mem.predict_next("отлив в бухте", ["сольники добираются до дальнего рифа", "штормовое предупреждение"], steps=2))
print(mem.bridge("отлив в бухте", "сольники добираются до дальнего рифа"))  # пересечение двух облаков находит мост!

# Эпизоды с ролевым связыванием и изоляцией по namespace
mem.add("Важно: проект Аврора-9, дедлайн в пятницу", salience=1.8, namespace="work")
mem.add("Меня зовут Алекс", salience=1.8, namespace="global")

# Длинные документы и файлы кода: авто-чанкинг с направленной цепью chunk[i] -> chunk[i+1]
ids = mem.add_document(long_source_or_markdown, source="auth/jwt.py", chunk_tokens=220, overlap_tokens=40)
hits = mem.recall("проверка kid заголовка JWT", top_k=3, expand_neighbors=1)  # подтягивает соседние чанки по порядку

# Сон (вычищает однократный шум, закрепляет важное и повторённое)
mem.sleep(hours=8.0, prune_threshold=0.25)

# Поиск по перефразировкам работает даже без общих слов!
print(mem.recall("когда сдача нашего главного релиза?", top_k=5, namespace="work"))

# Композиционный recall — нативная линейность, аналогия как частный случай (не отдельная функция):
# волна запроса = sum(encode(positive)) - sum(encode(negative)); термы запроса исключаются из выдачи.
print(mem.recall(positive=["king", "woman"], negative=["man"], top_k=3))   # -> queen
# В прокси включите --compose-relational: chat-модель сама раскладывает вопросы «X, но для Y»
# в positive/negative — без отдельного вызова со стороны пользователя.

# Масштабирование и сохранение (переиндексация из кэша эмбеддингов без повторных запросов!)
mem.resize("large")
mem.save("assistant.wmem")
mem = HolographicMemory.load("assistant.wmem", embedder=emb)
```

### 2. Менеджер контекста и чат-клиент (`SleepContextManager`, `EndlessChat`)
```python
from wavememory import EndlessChat, HolographicMemory, OpenAIEmbedder, SleepContextManager

emb = OpenAIEmbedder("http://127.0.0.1:1234/v1")
ctx = SleepContextManager(
    memory=HolographicMemory(embedder=emb, size="medium", auto_grow=True),
    context_limit=8192,            # полное окно модели
    max_window_tokens=None,        # по умолчанию около половины context_limit
    keep_recent_turns=6,           # минимум свежих реплик в точном окне
    sleep_pressure_threshold=24.0, # порог запуска авто-сна
    recall_top_k=5,                # максимум дедуплицированных воспоминаний
)

chat = EndlessChat(base_url="http://127.0.0.1:1234/v1", model="qwen/qwen3-8b", context_manager=ctx)
res = chat.ask("Когда дедлайн моего проекта?")
print(res["reply"], res["stats"])
```

### 3. Видность по `top-2` логитам и пропуск `softmax` (`wavememory.visibility`)
```python
import numpy as np
from wavememory import fast_decode_step, logit_visibility

# Шаг декодинга за O(V): пропускает полный exp()/softmax при (z1 - z2) / T >= 6.0 (~82% токенов)
# и выставляет `abstain=True`, когда видность V = 1 - exp(-(z1 - z2)) падает ниже порога.
step = fast_decode_step(logits_1d, gap_threshold=6.0, abstain_threshold=0.85)
if step["abstain"]:
    hits = mem.recall(current_text, top_k=3)
```
> **Честная оговорка про `--visibility-gate`:** в живом тесте на `qwen/qwen3-8b` видность `V_min` по двум логитам сравнялась по AUROC с полным 152K-`softmax` (`0.869` против `0.864`), сэкономила 100% лишних походов в память на известных фактах и поймала 80% галлюцинаций на приватных фактах. Но модель может *уверенно* соврать по жёсткому шаблону из претрейна (например, назвать порт `5432` для Postgres с `V = 1.0`). Для максимальной точности личной памяти оставляйте `--visibility-gate 0` (дефолт); включайте `--visibility-gate 0.95` для экономии дорогих вызовов или каскада «маленькая → большая модель».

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
- `examples/sleep_overflow.py` — компактная демонстрация `SleepContextManager` при переполнении.
- `examples/long_dialog_showcase.py` — реалистичный диалог на 50 шагов в узком окне 2048 токенов (таблица экономии токенов, вытеснения, циклы сна и подъём фактов 40-шаговой давности).
- `examples/coding_agent_memory.py` — память кодинг-агента: целые чанки кода с `file:lines`, изоляция по git-веткам, направленные правила `симптом → фикс`, чистка CI-логов во сне, перезапуск из `.wmem` и сравнение чанков с монолитным файлом.
- `examples/multi_agent_workflow.py` — команда агентов (Архитектор → Кодер → Ревьюер) на одной 10 МБ памяти: общие спецификации в `global`, приватные черновики по `namespace` и направленные правила ревью.
- `examples/proxy_lmstudio.py` — клиент `EndlessChat` для LM Studio / Ollama.
- `examples/live_lmstudio_cycle.py` — полный живой цикл на реальном LM Studio (`ctx=1024`, SSE, переполнение, рестарт).

---

## Лицензия

Этот проект распространяется под лицензией **GNU GPLv3** для открытых исследований и open-source проектов — Copyright (C) 2026 Igor Kriusov (`kriusovia@gmail.com`). См. [`LICENSE`](https://github.com/Volk-Arch/wavememory/blob/main/LICENSE) и [`NOTICE`](https://github.com/Volk-Arch/wavememory/blob/main/NOTICE).

Если вы хотите использовать архитектуру или код в закрытых коммерческих проектах без раскрытия исходного кода, свяжитесь с автором: `kriusovia@gmail.com`.

