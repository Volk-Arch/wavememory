#!/usr/bin/env python3
# Copyright 2026 Igor Kriusov
# Licensed under the GNU GPLv3 (see LICENSE).
"""Text-only WaveMemory demo, narrated from the AI assistant's point of view.

Drives the real MCP server (remember / recall) over stdio JSON-RPC on a
throwaway memory file and prints an article-ready transcript:
"I record this -> I ask that -> memory answers", including a free
paraphrase of a bug symptom, a cross-lingual paraphrase, honest
"don't know" abstention, and overnight sleep that forgets noise but
keeps what matters.

Run with any Python that has wavememory installed:
    python examples/demo_transcript.py                 # Russian (default)
    python examples/demo_transcript.py --lang en       # English
    python examples/demo_transcript.py --lang en --out demo.en.txt
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time

LANG = "ru"
OUT = None
argv = sys.argv[1:]
if "--lang" in argv:
    LANG = argv[argv.index("--lang") + 1]
if "--out" in argv:
    OUT = argv[argv.index("--out") + 1]
if LANG not in ("ru", "en"):
    LANG = "ru"

MEM = os.path.join(tempfile.gettempdir(), "wavememory_demo.wmem")
if os.path.exists(MEM):
    os.remove(MEM)

p = subprocess.Popen(
    [sys.executable, "-m", "wavememory.mcp_server",
     "--memory", MEM, "--namespace", "demo", "--embed-url", "local", "--size", "small"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", bufsize=1,
)
out, err = [], []
threading.Thread(target=lambda: [out.append(l.rstrip("\n")) for l in p.stdout], daemon=True).start()
threading.Thread(target=lambda: [err.append(l.rstrip("\n")) for l in p.stderr], daemon=True).start()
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


def wait(rid, timeout=180):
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


_lines = []


def say(s=""):
    print(s)
    _lines.append(s)


def hr(t=""):
    say("\n" + ("── " + t + " " if t else "") + "─" * max(0, 60 - len(t)))


NOISE_RU = [
    "ок", "спасибо", "понятно", "хорошо", "давай", "угу", "ясно", "принято",
    "отлично", "супер", "ладно", "договорились", "замётано", "плюс", "ага", "точно",
    "верно", "именно", "согласен", "быть может", "возможно", "наверное", "думаю да",
    "пожалуй", "едва ли", "вряд ли", "кто знает", "посмотрим", "как знать", "ну да",
    "ну нет", "ой", "ай", "эх", "ого", "ничего себе", "вот это да", "да ладно",
    "не может быть", "серьёзно", "правда", "что ж", "было бы", "едва",
]
NOISE_EN = [
    "ok", "thanks", "got it", "sure", "alright", "nice", "cool", "yes",
    "fine", "great", "awesome", "yep", "nope", "maybe", "perhaps", "probably",
    "i think so", "i guess", "doubt it", "who knows", "we'll see", "well yes",
    "well no", "oh", "ah", "hm", "wow", "no way", "seriously", "really",
    "indeed", "exactly", "agreed", "right", "correct", "sure thing", "you bet",
    "kind of", "sort of", "more or less", "barely", "hardly", "so so", "meh",
    "whatever", "anyway",
]

C = {
    "ru": {
        "title": " WaveMemory — текстовое демо. От лица ИИ-ассистента.",
        "intro": (
            "\nЯ — ИИ-ассистент, который работает над проектом от сессии к сессии.\n"
            "Обычно я просыпаюсь с амнезией: новый чат — и я не помню ни решений,\n"
            "ни прошлых багов. Но у меня есть долговременная память WaveMemory\n"
            "(локальная, без облака и API-ключей). Показываю, как я ею пользуюсь.\n"
        ),
        "s1": "Сцена 1. Записываю то, что узнал о проекте",
        "rec": 'Я: «Запомни: {txt}»',
        "rec_ok": "   → remember(...)  ⇒ сохранено, id={id}\n",
        "s2": "Сцена 2. Записываю починки багов — со связкой «симптом → фикс»",
        "fix": 'Я: «Запомни починку: {txt}»',
        "cause": '   симптом (cause): «{cause}»',
        "fix_ok": "   → remember(text, cause=...)  ⇒ id={id}, связь symptom→fix создана\n",
        "facts": [
            "Зависимости проекта — только numpy, scipy, pillow. Никаких нейросетей и тяжёлых библиотек.",
            "Проект UI-first: командной строки нет, основа — веб-студия, запуск python run.py.",
        ],
        "fixes": [
            ("Ловушка вейвлета 5/3: обратный лифтинг выполнять только в масштабе 0..255, деление на 255 — в самом конце. Константа +2 в (d_prev+d+2)//4 привязана к масштабу.",
             "реконструкция вейвлета давала ~10.9 dB при точном roundtrip"),
            ("Фикс нагрузки: ограничить пул воркеров до 8 и добавить таймаут 30 секунд на запрос.",
             "CPU usage spikes to 100% every midnight"),
        ],
        "bridge": (
            "\nПрошла неделя. Новый чат, я снова «с нуля». Но память осталась.\n"
            "Смотрите, что бывает, когда я спрашиваю — причём НЕ теми словами,\n"
            "которыми записывал.\n"
        ),
        "ask": 'Я спрашиваю: «{q}»',
        "found_t": "   Память: found=True, z={z}, confidence={c}",
        "top1": "   Топ-1 (id={id}, score={s:.3f}):",
        "found_f": '   Память: found=False — «не знаю, в памяти этого нет».',
        "conf_f": "           (confidence={c}, memories=[])",
        "queries": [
            ("Сцена 3. Описываю симптом СВОИМИ словами (перефразировка)",
             "вейвлетная сборка выдаёт ерунду порядка 10 децибел, хотя прямое и обратное преобразование совпадают",
             "в записи было «~10.9 dB при точном roundtrip» — других слов я не помню"),
            ("Сцена 4. Спрашиваю на другом языке, тоже свободно",
             "server load hits 100% at 00:00",
             "симптом был записан по-английски как «CPU usage spikes to 100% every midnight»"),
            ("Сцена 5. Обычный рабочий вопрос",
             "какие библиотеки можно добавлять в проект", ""),
            ("Сцена 6. Спрашиваю то, чего в памяти НЕТ (честный отказ)",
             "рецепт красного борща со свёклой и сметаной",
             "про борщ я ничего не записывал — память не должна выдумывать"),
            ("Сцена 7. Ещё один пустой вопрос",
             "курс акций Tesla на сегодня", ""),
        ],
        "s8": "Сцена 8. Ночь. Память спит и забывает мусор",
        "s8_intro": (
            "Я записываю кучу мелкого шума — обрывки разговора, не факты.\n"
            "А важные решения и починки уже в памяти, и я их вспоминал — они закрепились."
        ),
        "noise": NOISE_RU,
        "s8_sleep": (
            "   → на {n}-й записи память уснула сама (auto_slept=True):\n"
            "     было {before} записей → стало {after}. Мусор забыт, важное осталось."
        ),
        "s9a": "Сцена 9а. Проверяю: важное уцелело",
        "s9a_q": "какие библиотеки можно добавлять в проект",
        "s9a_note": "важный факт, который я вспоминал — защищён от забывания",
        "s9b": "Сцена 9б. Проверяю: мусор забыт",
        "s9b_q": "ок",
        "s9b_note": "это был мусор — память должна была его забыть за ночь",
        "outro": (
            "\n Итог: память находит починку по симптому (даже другими словами\n"
            " и на другом языке), отвечает на рабочие вопросы, честно говорит\n"
            " «не знаю» на то, чего в ней нет, и за ночь забывает мусор,\n"
            " оставляя важное. Локально, без облака.\n"
        ),
    },
    "en": {
        "title": " WaveMemory — a text demo, from the AI assistant's point of view.",
        "intro": (
            "\nI'm an AI assistant working on a project across sessions.\n"
            "Normally I wake up with amnesia: a new chat and I remember neither\n"
            "decisions nor past bugs. But I have long-term memory — WaveMemory\n"
            "(local, no cloud, no API keys). Here's how I use it.\n"
        ),
        "s1": "Scene 1. I record what I learned about the project",
        "rec": 'Me: "Remember: {txt}"',
        "rec_ok": "   → remember(...)  ⇒ stored, id={id}\n",
        "s2": "Scene 2. I record bug fixes — with a symptom → fix link",
        "fix": 'Me: "Remember this fix: {txt}"',
        "cause": '   symptom (cause): "{cause}"',
        "fix_ok": "   → remember(text, cause=...)  ⇒ id={id}, symptom→fix link created\n",
        "facts": [
            "Project dependencies are numpy, scipy, pillow only. No neural networks or heavy libraries.",
            "The project is UI-first: there is no CLI, the core is a web studio, launched with python run.py.",
        ],
        "fixes": [
            ("Wavelet 5/3 gotcha: run the inverse lifting only at the 0..255 scale; divide by 255 at the very end. The +2 constant in (d_prev+d+2)//4 is scale-bound.",
             "wavelet reconstruction gave ~10.9 dB despite an exact roundtrip"),
            ("Load fix: cap the worker pool at 8 and add a 30-second timeout per request.",
             "CPU usage spikes to 100% every midnight"),
        ],
        "bridge": (
            "\nA week passes. New chat, I'm a blank slate again. But the memory remains.\n"
            "Watch what happens when I ask — and NOT in the words I recorded.\n"
        ),
        "ask": 'I ask: "{q}"',
        "found_t": "   Memory: found=True, z={z}, confidence={c}",
        "top1": "   Top-1 (id={id}, score={s:.3f}):",
        "found_f": '   Memory: found=False — "I don\'t know, it\'s not in memory."',
        "conf_f": "           (confidence={c}, memories=[])",
        "queries": [
            ("Scene 3. I describe the symptom in MY OWN words (paraphrase)",
             "the wavelet rebuild outputs garbage around ten decibels even though the forward and inverse transforms agree",
             "the record said '~10.9 dB despite an exact roundtrip' — I don't recall those words"),
            ("Scene 4. I ask in another language, freely paraphrased",
             "сервер загружен на 100% в полночь",
             "the symptom was stored in English as 'CPU usage spikes to 100% every midnight'; I ask in Russian"),
            ("Scene 5. An ordinary working question",
             "which libraries am I allowed to add to the project", ""),
            ("Scene 6. I ask something that is NOT in memory (honest abstention)",
             "a recipe for red borscht with beets and sour cream",
             "I never recorded anything about borscht — memory must not make things up"),
            ("Scene 7. Another empty question",
             "Tesla stock price today", ""),
        ],
        "s8": "Scene 8. Night. Memory sleeps and forgets the noise",
        "s8_intro": (
            "I record a pile of small talk — fragments of conversation, not facts.\n"
            "The important decisions and fixes are already in memory, and I recalled them — they stuck."
        ),
        "noise": NOISE_EN,
        "s8_sleep": (
            "   → on record #{n} memory fell asleep on its own (auto_slept=True):\n"
            "     {before} entries before → {after} after. Noise forgotten, what matters kept."
        ),
        "s9a": "Scene 9a. Check: what matters survived",
        "s9a_q": "which libraries am I allowed to add to the project",
        "s9a_note": "an important fact I had recalled — protected from forgetting",
        "s9b": "Scene 9b. Check: the noise is forgotten",
        "s9b_q": "ok",
        "s9b_note": "that was noise — memory should have forgotten it overnight",
        "outro": (
            "\n Bottom line: memory finds the fix by symptom (even in other words\n"
            " and another language), answers working questions, honestly says\n"
            " 'I don't know' on what it doesn't have, and overnight forgets\n"
            " the noise while keeping what matters. Local, no cloud.\n"
        ),
    },
}
T = C[LANG]

wait(send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "demo", "version": "0"}}))
send("notifications/initialized", notify=True)

L = "=" * 64
say(L)
say(T["title"])
say(L)
say(T["intro"])

hr(T["s1"])
for txt in T["facts"]:
    r = call("remember", {"text": txt, "namespace": "demo"})
    say(T["rec"].format(txt=txt))
    say(T["rec_ok"].format(id=r.get("id")))

hr(T["s2"])
for txt, cause in T["fixes"]:
    r = call("remember", {"text": txt, "cause": cause, "namespace": "demo"})
    say(T["fix"].format(txt=txt))
    say(T["cause"].format(cause=cause))
    say(T["fix_ok"].format(id=r.get("id")))

say(T["bridge"])


def ask(scene, question, note=""):
    hr(scene)
    say(T["ask"].format(q=question))
    if note:
        say(f"   ({note})")
    r = call("recall", {"query": question, "namespace": "demo", "top_k": 3})
    found = r.get("found")
    mems = r.get("memories", [])
    say("   → recall(query=...)")
    if not found:
        say(T["found_f"])
        say(T["conf_f"].format(c=r.get("confidence")))
    else:
        top = mems[0]
        say(T["found_t"].format(z=r.get("z_score"), c=r.get("confidence")))
        say(T["top1"].format(id=top["id"], s=top["score"]))
        say(f'      «{top["text"]}»' if LANG == "ru" else f'      "{top["text"]}"')
    say()


for scene, q, note in T["queries"]:
    ask(scene, q, note)

# ---- Scene 8: overnight sleep forgets noise, keeps what matters ----
hr(T["s8"])
say(T["s8_intro"])
say()
prev_total = None
slept = False
for i, nt in enumerate(T["noise"]):
    r = call("remember", {"text": nt, "importance": 0.5, "namespace": "demo"})
    if r.get("auto_slept"):
        say(T["s8_sleep"].format(n=i + 1, before=prev_total, after=r.get("total_items")))
        slept = True
        break
    prev_total = r.get("total_items")
if not slept:
    say(f"   (auto-sleep not triggered within {len(T['noise'])} noise records; total={prev_total})")
say()

# ---- Scene 9: important survived, noise forgotten ----
ask(T["s9a"], T["s9a_q"], T["s9a_note"])
ask(T["s9b"], T["s9b_q"], T["s9b_note"])

say(L)
say(T["outro"])
say(L)
p.terminate()
try:
    os.remove(MEM)
except OSError:
    pass

if OUT:
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
