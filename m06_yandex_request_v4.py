from openai import OpenAI; import json; import jsonschema; import os; from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("YANDEX_API_KEY")
YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")
if not API_KEY or not YANDEX_FOLDER_ID:
    print("Ошибка: Не заданы переменные окружения в файле .env")
    raise SystemExit(1)
# Доступные модели: glm-5.4, deepseek-v4.1-flash, qwen3.6-35b-a3b, aliceai-llm-flash, aliceai-llm, yandexgpt-5.1, yandexgpt-5-pro
MODEL = f"gpt://{YANDEX_FOLDER_ID}/qwen3.6-35b-a3b"
BASE_URL = "https://ai.api.cloud.yandex.net/v1"
EFFORT = "low" if "glm-5.4" in MODEL else "none"
TEMPERATURE = 0.2; MAX_TOKENS = 300
MESSAGES = [
    {"role": "system", "content": "Ты — QA-инженер. Возвращай только JSON, без пояснений."},
    {"role": "user",   "content": 'Сгенерируй 2 юзеров. Пример: [{"name": "Ян Бонд", "email": "yan@mail.ru"}]'}
]
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
try:
    response = client.chat.completions.create(model=MODEL, messages=MESSAGES,
        temperature=TEMPERATURE, max_tokens=MAX_TOKENS, reasoning_effort=EFFORT)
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
print(f"base_url:      {client.base_url}")
print(f"model:         {MODEL}")
print(f"temperature:   {TEMPERATURE}")
print(f"max_completion_tokens:    {MAX_TOKENS}")

print("=" * 60)
print("ПАРАМЕТРЫ ОТВЕТА")
print("=" * 60)
print(f"id:                       {response.id}")
print(f"created:                  {response.created}")
print(f"model (факт. ответа):     {response.model}")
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