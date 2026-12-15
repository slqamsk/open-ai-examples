import datetime
import logging
import requests
from openai import OpenAI; import json; import jsonschema; import os; from dotenv import load_dotenv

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

TEMPERATURE = 0.2
MAX_TOKENS = 5000

# --- Сервисы из m06_weather_v002.py ---
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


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


def get_coordinates(city_name: str) -> str:
    """Возвращает координаты и часовой пояс по названию города (JSON-строка)."""
    params = {
        "name": city_name,
        "count": 1,
        "language": "ru",
        "format": "json",
    }
    try:
        response = requests.get(GEOCODING_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return json.dumps({"error": f"Ошибка запроса геокодера: {e}"},
                          ensure_ascii=False)

    if not data.get("results"):
        return json.dumps({"error": f"Город «{city_name}» не найден"},
                          ensure_ascii=False)

    city = data["results"][0]
    return json.dumps({
        "name": city.get("name", city_name),
        "country": city.get("country"),
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "timezone": city.get("timezone", "UTC"),
    }, ensure_ascii=False)


def get_weather(latitude: float, longitude: float,
                timezone_name: str = "UTC") -> str:
    """Возвращает текущую погоду по координатам (JSON-строка)."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "apparent_temperature,wind_speed_10m"
        ),
        "timezone": timezone_name,
    }
    try:
        response = requests.get(FORECAST_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return json.dumps({"error": f"Ошибка запроса погоды: {e}"},
                          ensure_ascii=False)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": f"Ошибка обработки ответа: {e}"},
                          ensure_ascii=False)

    current = data["current"]
    return json.dumps({
        "timezone": timezone_name,
        "local_time": current["time"],
        "temperature_c": current["temperature_2m"],
        "apparent_temperature_c": current["apparent_temperature"],
        "humidity_percent": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
    }, ensure_ascii=False)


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
    },
    {
        "type": "function",
        "function": {
            "name": "get_coordinates",
            "description": (
                "Возвращает координаты (широту, долготу) и часовой пояс "
                "по названию города. Используй перед get_weather, если "
                "пользователь назвал город, а не координаты."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city_name": {
                        "type": "string",
                        "description": "Название города, например «Москва»"
                    }
                },
                "required": ["city_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Возвращает текущую погоду (температуру, ощущаемую "
                "температуру, влажность, ветер) по координатам."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {
                        "type": "number",
                        "description": "Широта"
                    },
                    "longitude": {
                        "type": "number",
                        "description": "Долгота"
                    },
                    "timezone_name": {
                        "type": "string",
                        "description": (
                            "Часовой пояс в формате IANA, например "
                            "'Europe/Moscow'. Получается из get_coordinates."
                        )
                    }
                },
                "required": ["latitude", "longitude"]
            }
        }
    }
]


def execute_tool(tc) -> str:
    """Выполняет вызванный инструмент по имени."""
    name = tc.function.name
    try:
        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
    except json.JSONDecodeError:
        return json.dumps(
            {"error": f"Не удалось разобрать аргументы: {tc.function.arguments}"},
            ensure_ascii=False,
        )

    if name == "get_current_time":
        return get_current_time()
    if name == "get_coordinates":
        return get_coordinates(args.get("city_name", ""))
    if name == "get_weather":
        return get_weather(
            args.get("latitude"),
            args.get("longitude"),
            args.get("timezone_name", "UTC"),
        )
    return json.dumps({"error": f"Неизвестный инструмент: {name}"},
                      ensure_ascii=False)


client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

MESSAGES = [
    {"role": "system", "content": (
        "Ты — полезный ассистент. У тебя есть инструменты:\n"
        "- get_current_time — текущее время;\n"
        "- get_coordinates — координаты и часовой пояс по названию города;\n"
        "- get_weather — текущая погода по координатам.\n"
        "Если спрашивают о текущем времени — вызывай get_current_time. "
        "Если спрашивают о погоде в городе — сначала вызови get_coordinates, "
        "затем передай полученные latitude, longitude и timezone в get_weather. "
        "Не выдумывай координаты и данные о погоде — всегда бери из инструментов."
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