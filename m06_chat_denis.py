import json
import os
import sys
import urllib.request

MODEL = "gemma4:e4b"
URL = "http://localhost:11434/api/chat"
chat_name = sys.argv[1] if len(sys.argv) > 1 else "default"
history_file = f"chat_{chat_name}.json"

messages = json.load(open(history_file, encoding="utf-8")) if os.path.exists(history_file) else []
print(f"Чат: '{chat_name}' | Сообщений в истории: {len(messages)} | Выход: exit\n")

while True:
    try:
        user_input = input("Вы: ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not user_input or user_input.lower() in ("exit", "quit", "/bye"):
        break

    messages.append({"role": "user", "content": user_input})
    req = urllib.request.Request(
        URL,
        data=json.dumps({"model": MODEL, "messages": messages, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    print("Gemma: ", end="", flush=True)
    reply = ""
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            chunk = json.loads(line.decode("utf-8"))
            text = chunk.get("message", {}).get("content", "")
            print(text, end="", flush=True)
            reply += text
    print("\n")

    messages.append({"role": "assistant", "content": reply})
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)
