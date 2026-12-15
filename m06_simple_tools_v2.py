from openai import OpenAI
import json
import datetime

API_KEY = "ollama"
MODEL = "qwen2.5:3b"
BASE_URL = "http://localhost:11434/v1"

TEMPERATURE = 0.2
MAX_TOKENS = 300


# 0. Хелпер для вывода «сырых» данных запроса и ответа
def call_llm(client, **kwargs):
    print("=" * 60)
    print(">>> ЗАПРОС (RAW, что уходит в модель):")
    print("=" * 60)
    print(json.dumps(kwargs, ensure_ascii=False, indent=2, default=str))
    print("-" * 60)

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:
        print("Ошибка вызова:", type(e).__name__, e)
        raise SystemExit(1)

    print("=" * 60)
    print("<<< ОТВЕТ (RAW, что пришло от модели):")
    print("=" * 60)
    try:
        # Pydantic v2 — самый «сырой» из удобных вариантов
        print(resp.model_dump_json(indent=2))
    except AttributeError:
        # Фолбэк для старых версий SDK
        print(json.dumps(resp.model_dump(), ensure_ascii=False,
                         indent=2, default=str))
    print("-" * 60)
    return resp


# 1. Функция-инструмент
def get_current_time() -> str:
    """Возвращает текущее время в формате ЧЧ:ММ:СС."""
    return datetime.datetime.now().strftime("%H:%M:%S")


# 2. Описание инструмента в формате OpenAI
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Возвращает текущее время (часы, минуты, секунды).",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]

# 3. Системный промпт + запрос пользователя
MESSAGES = [
    {"role": "system", "content": (
        "Если пользователь спрашивает о текущем времени, "
        "обязательно вызывай инструмент get_current_time."
    )},
    {"role": "user", "content": "Сколько сейчас времени?"}
]

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# 4. Первый вызов — ожидаем tool_calls
response = call_llm(
    client,
    model=MODEL,
    messages=MESSAGES,
    tools=TOOLS,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
    reasoning_effort="none"
)

message = response.choices[0].message
tool_calls = message.tool_calls

print("=" * 60)
if not tool_calls:
    print("Модель НЕ вызвала инструмент. Ответ текстом:")
    print(message.content)
    print("=" * 60)
    raise SystemExit(0)

print("Модель вызвала инструмент(ы):")
for tc in tool_calls:
    func_name = tc.function.name
    args = json.loads(tc.function.arguments) if tc.function.arguments else {}
    print(f"  → {func_name}({args})")

# 5. Выполняем вызванный инструмент
call = tool_calls[0]
if call.function.name == "get_current_time":
    result = get_current_time()
else:
    result = f"Неизвестный инструмент: {call.function.name}"

print(f"Результат выполнения: {result}")
print("=" * 60)

# 6. Отправляем результат обратно модели для финального ответа
MESSAGES.append({
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments
            }
        }
    ]
})
MESSAGES.append({
    "role": "tool",
    "tool_call_id": call.id,
    "content": result
})

final_response = call_llm(
    client,
    model=MODEL,
    messages=MESSAGES,
    tools=TOOLS,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
    reasoning_effort="none"
)

print("Финальный ответ модели:")
print(final_response.choices[0].message.content)