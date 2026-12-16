#!/usr/bin/env python3
# Copyright 2026 Igor Kriusov
# Licensed under the GNU GPLv3 (see LICENSE).
"""Text-only WaveMemory demo, narrated from the AI assistant's point of view.

Drives the real MCP server (remember / recall) over stdio JSON-RPC on a
throwaway memory file and prints an article-ready transcript:
"I record this -> I ask that -> memory answers", including a free
paraphrase of a bug symptom, a cross-lingual paraphrase, and honest
"don't know" abstention on out-of-domain questions.

Run with any Python that has wavememory installed:
    python examples/demo_transcript.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time

MEM = os.path.join(tempfile.gettempdir(), "wavememory_demo.wmem")
if os.path.exists(MEM):
    os.remove(MEM)

p = subprocess.Popen(
    [sys.executable, "-m", "wavememory.mcp_server",
     "--memory", MEM, "--namespace", "demo", "--embed-url", "local"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", bufsize=1,
)
out = []
threading.Thread(target=lambda: [out.append(l.rstrip("\n")) for l in p.stdout], daemon=True).start()
_id = 0


def send(method, params=None, notify=False):
    global _id
    m = {"jsonrpc": "2.0", "method": method}
    if not notify:
        _id += 1
        m["id"] = _id
    if params is not None:
        m["params"] = params
    p.stdin.write(json.dumps(m) + "\n")
    p.stdin.flush()
    return None if notify else _id


def wait(rid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for l in out:
            try:
                o = json.loads(l)
            except Exception:
                continue
            if o.get("id") == rid:
                return o
        if p.poll() is not None:
            return None
        time.sleep(0.1)
    return None


def call(name, args):
    r = wait(send("tools/call", {"name": name, "arguments": args}))
    res = r.get("result", {}) if r else {}
    sc = res.get("structuredContent")
    if sc is not None:
        return sc
    try:
        return json.loads(res["content"][0]["text"])
    except Exception:
        return {}


wait(send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "demo", "version": "0"}}))
send("notifications/initialized", notify=True)

L = "=" * 64


def hr(t=""):
    print("\n" + ("── " + t + " " if t else "") + "─" * max(0, 60 - len(t)))


print(L)
print(" WaveMemory — текстовое демо. От лица ИИ-ассистента.")
print(L)
print("""
Я — ИИ-ассистент, который работает над проектом от сессии к сессии.
Обычно я просыпаюсь с амнезией: новый чат — и я не помню ни решений,
ни прошлых багов. Но у меня есть долговременная память WaveMemory
(локальная, без облака и API-ключей). Показываю, как я ею пользуюсь.
""")

hr("Сцена 1. Записываю то, что узнал о проекте")
for txt in [
    "Зависимости проекта — только numpy, scipy, pillow. Никаких нейросетей и тяжёлых библиотек.",
    "Проект UI-first: командной строки нет, основа — веб-студия, запуск python run.py.",
]:
    r = call("remember", {"text": txt, "namespace": "demo"})
    print(f'Я: «Запомни: {txt}»')
    print(f'   → remember(...)  ⇒ сохранено, id={r.get("id")}\n')

hr("Сцена 2. Записываю починки багов — со связкой «симптом → фикс»")
for txt, cause in [
    ("Ловушка вейвлета 5/3: обратный лифтинг выполнять только в масштабе 0..255, деление на 255 — в самом конце. Константа +2 в (d_prev+d+2)//4 привязана к масштабу.",
     "реконструкция вейвлета давала ~10.9 dB при точном roundtrip"),
    ("Фикс нагрузки: ограничить пул воркеров до 8 и добавить таймаут 30 секунд на запрос.",
     "CPU usage spikes to 100% every midnight"),
]:
    r = call("remember", {"text": txt, "cause": cause, "namespace": "demo"})
    print(f'Я: «Запомни починку: {txt}»')
    print(f'   симптом (cause): «{cause}»')
    print(f'   → remember(text, cause=...)  ⇒ id={r.get("id")}, связь symptom→fix создана\n')

print("""
Прошла неделя. Новый чат, я снова «с нуля». Но память осталась.
Смотрите, что бывает, когда я спрашиваю — причём НЕ теми словами,
которыми записывал.
""")


def ask(scene, question, note=""):
    hr(scene)
    print(f'Я спрашиваю: «{question}»')
    if note:
        print(f'   ({note})')
    r = call("recall", {"query": question, "namespace": "demo", "top_k": 3})
    found = r.get("found")
    mems = r.get("memories", [])
    print("   → recall(query=...)")
    if not found:
        print("   Память: found=False — «не знаю, в памяти этого нет».")
        print(f'           (confidence={r.get("confidence")}, memories=[])')
    else:
        top = mems[0]
        print(f'   Память: found=True, z={r.get("z_score")}, confidence={r.get("confidence")}')
        print(f'   Топ-1 (id={top["id"]}, score={top["score"]:.3f}):')
        print(f'      «{top["text"]}»')
    print()


ask("Сцена 3. Описываю симптом СВОИМИ словами (перефразировка)",
    "вейвлетная сборка выдаёт ерунду порядка 10 децибел, хотя прямое и обратное преобразование совпадают",
    "в записи было «~10.9 dB при точном roundtrip» — других слов я не помню")

ask("Сцена 4. Спрашиваю на другом языке, тоже свободно",
    "server load hits 100% at 00:00",
    "симптом был записан по-английски как «CPU usage spikes to 100% every midnight»")

ask("Сцена 5. Обычный рабочий вопрос",
    "какие библиотеки можно добавлять в проект")

ask("Сцена 6. Спрашиваю то, чего в памяти НЕТ (честный отказ)",
    "рецепт красного борща со свёклой и сметаной",
    "про борщ я ничего не записывал — память не должна выдумывать")

ask("Сцена 7. Ещё один пустой вопрос",
    "курс акций Tesla на сегодня")

print(L)
print(" Итог: память находит починку по симптому (даже другими словами")
print(" и на другом языке), отвечает на рабочие вопросы и честно говорит")
print(" «не знаю» на то, чего в ней нет. Локально, без облака.")
print(L)
p.terminate()
try:
    os.remove(MEM)
except OSError:
    pass
