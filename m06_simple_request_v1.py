from openai import OpenAI; import json; import jsonschema
MODEL = "qwen2.5:3b"; TEMPERATURE = 0.2; MAX_TOKENS = 300
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama" # Не требуется для работы, но требуется для синтаксиса команды OpenAI
MESSAGES = [
    {"role": "system", "content": "Ты — QA-инженер."},
    {"role": "user",   "content": "Предложи 3 тест-кейса для формы логина."}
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