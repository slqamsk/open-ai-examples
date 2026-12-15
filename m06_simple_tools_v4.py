from openai import OpenAI
import json
import datetime
import logging

# --- Логирование только в файл ---
LOG_FILE = "m06_simple_tools.log"

logger = logging.getLogger("m06_chatbot")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()

file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
)
logger.addHandler(file_handler)

API_KEY = "ollama"
MODEL = "qwen2.5:3b"
BASE_URL = "http://localhost:11434/v1"

TEMPERATURE = 0.2
MAX_TOKENS = 500


def call_llm(client, **kwargs):
    """Обёртка над chat.completions.create с сырым логированием в файл."""
    logger.info("=" * 60)
    logger.info(">>> ЗАПРОС (RAW, что уходит в модель):")
    logger.info("=" * 60)
    logger.info(json.dumps(kwargs, ensure_ascii=False, indent=2, default=str))
    logger.info("-" * 60)

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:
        logger.error("Ошибка вызова: %s: %s", type(e).__name__, e)
        raise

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


def execute_tool(tc) -> str:
    """Выполняет вызванный инструмент по имени."""
    name = tc.function.name
    if name == "get_current_time":
        return get_current_time()
    return f"Неизвестный инструмент: {name}"


client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

MESSAGES = [
    {"role": "system", "content": (
        "Ты — полезный ассистент. Если пользователь спрашивает о текущем времени, "
        "обязательно вызывай инструмент get_current_time."
    )}
]

logger.info("=" * 60)
logger.info("Запуск чат-бота. Модель: %s, BASE_URL: %s", MODEL, BASE_URL)
logger.info("=" * 60)

print("Консольный чат-бот. Введите сообщение или /exit для выхода.\n")

while True:
    try:
        user_input = input("Вы: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nВыход.")
        break

    if user_input == "/exit":
        print("Выход.")
        break
    if not user_input:
        continue

    logger.info("ПОЛЬЗОВАТЕЛЬ: %s", user_input)
    MESSAGES.append({"role": "user", "content": user_input})

    # Цикл: пока модель не вернёт финальный ответ без tool_calls
    while True:
        try:
            response = call_llm(
                client,
                model=MODEL,
                messages=MESSAGES,
                tools=TOOLS,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                reasoning_effort="none"
            )
        except Exception as e:
            print(f"Ошибка вызова модели: {e}")
            logger.error("Вызов модели не удался: %s", e)
            break

        message = response.choices[0].message

        if not message.tool_calls:
            print(f"Бот: {message.content}")
            logger.info("БОТ: %s", message.content)
            MESSAGES.append({"role": "assistant", "content": message.content})
            break

        # Модель запросила вызов инструмента(ов)
        MESSAGES.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in message.tool_calls
            ]
        })

        for tc in message.tool_calls:
            result = execute_tool(tc)
            logger.info("ИНСТРУМЕНТ %s(%s) → %s",
                        tc.function.name, tc.function.arguments, result)
            MESSAGES.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })

logger.info("Чат-бот завершён.")