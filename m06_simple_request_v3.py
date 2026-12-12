from openai import OpenAI; import json; import jsonschema
MODEL = "qwen2.5:3b"; TEMPERATURE = 1.9; MAX_TOKENS = 300
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama" # Не требуется для работы, но требуется для синтаксиса команды OpenAI
MESSAGES = [
    {"role": "system", "content": "Ты — QA-инженер. Возвращай только JSON, без пояснений."},
    {"role": "user",   "content": 'Сгенерируй 2 юзеров. Пример: [{"name": "Ян Бонд", "email": "yan@mail.ru"}]'}
]
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
try:
    response = client.chat.completions.create(
        model=MODEL,
        messages=MESSAGES,
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS
    )
except Exception as e:
    print("Ошибка вызова:", type(e).__name__, e)
    raise SystemExit(1)
print("-" * 60)
print("ТЕКСТ ОТВЕТА:")
print(response.choices[0].message.content)
print("-" * 60)

print("=" * 60)
print("ПАРАМЕТРЫ ЗАПРОСА")
print("=" * 60)
for m in MESSAGES:
    print(f"role={m['role']}, len={len(m['content'])}")
    print(f"       {m['content']}")
print(f"base_url:      {client.base_url}")     # ← из client
print(f"model:         {MODEL}")                # ← из константы
print(f"temperature:   {TEMPERATURE}")          # ← из константы
print(f"max_completion_tokens:    {MAX_TOKENS}")           # ← из константы

print("=" * 60)
print("ПАРАМЕТРЫ ОТВЕТА")
print("=" * 60)
print(f"id:                       {response.id}")
print(f"created:                  {response.created}")
print(f"model (факт. ответа):     {response.model}")   # ← из response
print(f"finish_reason:            {response.choices[0].finish_reason}")

print("-" * 60)
print("ИСПОЛЬЗОВАНИЕ ТОКЕНОВ")
print("-" * 60)
print(f"usage.prompt_tokens:      {response.usage.prompt_tokens}")
print(f"usage.completion_tokens:  {response.usage.completion_tokens}")
print(f"usage.total_tokens:       {response.usage.total_tokens}")

# --- ВАЛИДАЦИЯ: синтаксис JSON ---
try:
    data = json.loads(response.choices[0].message.content)
except json.JSONDecodeError as e:
    print("Модель вернула не-JSON:", e)
    raise SystemExit(1)

print("-" * 60)
print("Ответ является валидным JSON")
print("-" * 60)

# --- ВАЛИДАЦИЯ: структура по схеме ---
SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name":  {"type": "string"},
            "email": {"type": "string"}
        },
        "required": ["name", "email"],
        "additionalProperties": False
    }
}
try:
    jsonschema.validate(instance=data, schema=SCHEMA)
except jsonschema.ValidationError as e:
    print("Не соответствует схеме:", e.message)
    print("Где именно:", list(e.absolute_path))
    raise SystemExit(1)
print("-" * 60)
print("Ответ соответствует схеме")
print("-" * 60)