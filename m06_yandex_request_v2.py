from openai import OpenAI; import json; import jsonschema; import os; from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("YANDEX_API_KEY")
YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")
if not API_KEY or not YANDEX_FOLDER_ID:
    print("Ошибка: Не заданы переменные окружения в файле .env")
    raise SystemExit(1)

MODEL = f"gpt://{YANDEX_FOLDER_ID}/aliceai-llm-flash"
BASE_URL = "https://ai.api.cloud.yandex.net/v1"

TEMPERATURE = 0.2; MAX_TOKENS = 300
MESSAGES = [
    {"role": "system", "content": "Ты — QA-инженер."},
    {"role": "user",   "content": "Предложи 3 тест-кейса для формы логина."}
]
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
try:
    response = client.chat.completions.create(model=MODEL, messages=MESSAGES,
        temperature=TEMPERATURE, max_tokens=MAX_TOKENS, reasoning_effort="none")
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