import json
import requests
from openai import OpenAI

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# --- Настройка клиента (локальный Ollama, OpenAI-совместимый API) ---
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)
MODEL = "qwen2.5-coder:7b"


# ============ 1. РЕАЛЬНЫЕ ФУНКЦИИ (взяты из вашего скрипта) ============

def get_coordinates_by_city(city_name: str) -> dict:
    """Возвращает координаты, часовой пояс и отображаемое имя города."""
    params = {"name": city_name, "count": 1, "language": "ru", "format": "json"}
    response = requests.get(GEOCODING_URL, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    if not data.get("results"):
        return {"error": f"Город «{city_name}» не найден"}

    city = data["results"][0]
    display_name = city.get("name", city_name)
    country = city.get("country")
    if country:
        display_name = f"{display_name}, {country}"

    return {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "timezone": city.get("timezone", "UTC"),
        "display_name": display_name,
    }


def get_weather_by_coordinates(latitude: float, longitude: float,
                               timezone_name: str = "auto") -> dict:
    """Возвращает текущую погоду по координатам."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": ("temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,wind_speed_10m"),
        "timezone": timezone_name,  # "auto" — Open-Meteo определит сам
    }
    response = requests.get(FORECAST_URL, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    current = data["current"]
    return {
        "temperature_c": current["temperature_2m"],
        "apparent_temperature_c": current["apparent_temperature"],
        "humidity_percent": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
        "time_local": current["time"],
        "utc_offset_seconds": data.get("utc_offset_seconds", 0),
    }


# ============ 2. ОПИСАНИЕ ИНСТРУМЕНТОВ (схемы для LLM) ============

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_coordinates_by_city",
            "description": (
                "Находит координаты (широту и долготу), часовой пояс и "
                "отображаемое имя города по его названию. Используй, если "
                "пользователь спрашивает про город, а координат у тебя нет."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city_name": {
                        "type": "string",
                        "description": "Название города, например «Москва»",
                    }
                },
                "required": ["city_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_by_coordinates",
            "description": (
                "Возвращает текущую погоду (температуру, влажность, ветер) "
                "по широте и долготе. Требует координаты — если их нет, "
                "сначала вызови get_coordinates_by_city."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {"type": "number", "description": "Широта"},
                    "longitude": {"type": "number", "description": "Долгота"},
                    "timezone_name": {
                        "type": "string",
                        "description": "Часовой пояс (например 'Europe/Moscow') или 'auto'",
                    },
                },
                "required": ["latitude", "longitude"],
            },
        },
    },
]

# ============ 3. ДИСПЕТЧЕР ВЫЗОВОВ ============

FUNCTIONS = {
    "get_coordinates_by_city": get_coordinates_by_city,
    "get_weather_by_coordinates": get_weather_by_coordinates,
}


def run_tool(name: str, arguments: dict) -> dict:
    func = FUNCTIONS.get(name)
    if func is None:
        return {"error": f"Неизвестный инструмент: {name}"}
    try:
        return func(**arguments)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ============ 4. ЦИКЛ ДИАЛОГА С tool_calls ============

def chat(user_query: str, max_steps: int = 6) -> str:
    messages = [{"role": "user", "content": user_query}]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",  # модель сама решает, вызывать ли инструмент
        )
        msg = response.choices[0].message
        messages.append(msg)  # важно: добавляем ответ ассистента в историю

        # Случай 1: модель дала финальный текстовый ответ
        if not msg.tool_calls:
            print(f"\n[Финальный ответ]\n{msg.content}")
            return msg.content

        # Случай 2: модель просит вызвать один или несколько инструментов
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            raw_args = tool_call.function.arguments or "{}"
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError:
                arguments = {}

            print(f"\n[Вызов инструмента] {name}({arguments})")
            result = run_tool(name, arguments)
            print(f"[Результат] {result}")

            # Возвращаем результат модели — она продолжит рассуждение
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    print("Превышен лимит шагов — модель не пришла к финальному ответу.")
    return ""


if __name__ == "__main__":
    chat("Какая сейчас погода в Москве?")