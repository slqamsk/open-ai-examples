from openai import OpenAI
import json
import datetime
import logging

# --- Настройка логирования ---
LOG_FILE = "m06_simple_tools.log"
CONSOLE_OUTPUT = True  # False — писать только в файл

logger = logging.getLogger("m06_simple_tools")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()

# Файл: с временем и уровнем
file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
)
logger.addHandler(file_handler)

# Консоль: без префиксов, как раньше
if CONSOLE_OUTPUT:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)

API_KEY = "ollama"
MODEL = "qwen2.5:3b"
BASE_URL = "http://localhost:11434/v1"

TEMPERATURE = 0.2
MAX_TOKENS = 300


def call_llm(client, **kwargs):
    logger.info("=" * 60)
    logger.info(">>> ЗАПРОС (RAW, что уходит в модель):")
    logger.info("=" * 60)
    logger.info(json.dumps(kwargs, ensure_ascii=False, indent=2, default=str))
    logger.info("-" * 60)

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:
        logger.error("Ошибка вызова: %s: %s", type(e).__name__, e)
        raise SystemExit(1)

    logger.info("=" * 60)
    logger.info("<<< ОТВЕТ (RAW, что пришло от модели):")
    logger.info("=" * 60)
    try:
        logger.info(resp.model_dump_json(indent=2))
    except AttributeError:
        logger.info(json.dumps(resp.model_dump(), ensure_ascii=False,
                               indent=2, default=str))
    logger.info("-" * 60)
    return resp


def get_current_time() -> str:
    """Возвращает текущее время в формате ЧЧ:ММ:СС."""
    return datetime.datetime.now().strftime("%H:%M:%S")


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

MESSAGES = [
    {"role": "system", "content": (
        "Если пользователь спрашивает о текущем времени, "
        "обязательно вызывай инструмент get_current_time."
    )},
    {"role": "user", "content": "Сколько сейчас времени?"}
]

# --- Стартовая шапка в логе ---
logger.info("=" * 60)
logger.info("Запуск скрипта m06_simple_tools")
logger.info("Лог-файл: %s", LOG_FILE)
logger.info("Модель: %s, BASE_URL: %s", MODEL, BASE_URL)
logger.info("=" * 60)

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# --- Первый вызов: ожидаем tool_calls ---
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

logger.info("=" * 60)
if not tool_calls:
    logger.warning("Модель НЕ вызвала инструмент. Ответ текстом:")
    logger.info(message.content or "")
    logger.info("=" * 60)
    logger.info("Скрипт завершён.")
    raise SystemExit(0)

logger.info("Модель вызвала инструмент(ы):")
for tc in tool_calls:
    func_name = tc.function.name
    args = json.loads(tc.function.arguments) if tc.function.arguments else {}
    logger.info("  → %s(%s)", func_name, args)

call = tool_calls[0]
if call.function.name == "get_current_time":
    result = get_current_time()
else:
    result = f"Неизвестный инструмент: {call.function.name}"

logger.info("Результат выполнения: %s", result)
logger.info("=" * 60)

# --- Отправляем результат обратно модели ---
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

logger.info("Финальный ответ модели:")
logger.info(final_response.choices[0].message.content or "")
logger.info("Скрипт завершён.")