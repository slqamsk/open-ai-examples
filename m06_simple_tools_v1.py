from openai import OpenAI
import json
import datetime

API_KEY = "ollama"
MODEL = "qwen2.5-coder:7b"
BASE_URL = "http://localhost:11434/v1"

TEMPERATURE = 0.2
MAX_TOKENS = 300

# 1. Определяем функцию, которую будет вызывать модель
def get_current_time() -> str:
    """Возвращает текущее время в формате ЧЧ:ММ:СС."""
    return datetime.datetime.now().strftime("%H:%M:%S")

# 2. Описываем инструмент в формате OpenAI (JSON Schema)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Возвращает текущее время (часы, минуты, секунды).",
            "parameters": {
                "type": "object",
                "properties": {},       # инструменту не нужны аргументы
                "required": []
            }
        }
    }
]

# 3. Сообщение пользователя
MESSAGES = [
    {"role": "user", "content": "Который час?"}
]

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

try:
    # 4. Отправляем запрос с инструментом
    response = client.chat.completions.create(
        model=MODEL,
        messages=MESSAGES,
        tools=TOOLS,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        reasoning_effort="none"
    )
except Exception as e:
    print("Ошибка вызова:", type(e).__name__, e)
    raise SystemExit(1)

# 5. Проверяем, вернула ли модель tool_calls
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
    # Аргументы приходят как JSON-строка[reference:2]
    args = json.loads(tc.function.arguments) if tc.function.arguments else {}
    print(f"  → {func_name}({args})")

# 6. Выполняем вызванный инструмент (в данном случае — один)
#    Для простоты обрабатываем только первый вызов
call = tool_calls[0]
if call.function.name == "get_current_time":
    result = get_current_time()
else:
    result = f"Неизвестный инструмент: {call.function.name}"

print(f"Результат выполнения: {result}")
print("=" * 60)

# 7. (Опционально) Отправляем результат обратно модели,
#    чтобы получить финальный ответ с учётом времени.
#    Формат сообщений соответствует OpenAI-совместимому API Ollama[reference:3].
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

try:
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=MESSAGES,
        tools=TOOLS,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        reasoning_effort="none"
    )
    print("Финальный ответ модели:")
    print(final_response.choices[0].message.content)
except Exception as e:
    print("Ошибка при получении финального ответа:", type(e).__name__, e)