import requests
from datetime import datetime, timezone, timedelta

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def get_location(city_name: str):
    """Возвращает (широту, долготу, часовой пояс, отображаемое имя) или None."""
    params = {
        "name": city_name,
        "count": 1,
        "language": "ru",
        "format": "json",
    }

    response = requests.get(GEOCODING_URL, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    if not data.get("results"):
        return None

    city = data["results"][0]
    display_name = city.get("name", city_name)
    country = city.get("country")
    if country:
        display_name = f"{display_name}, {country}"

    return (
        city["latitude"],
        city["longitude"],
        city.get("timezone", "UTC"),
        display_name,
    )


def get_weather(latitude: float, longitude: float, timezone_name: str):
    """Возвращает словарь с текущей погодой и смещением UTC."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "apparent_temperature,wind_speed_10m"
        ),
        "timezone": timezone_name,
    }

    response = requests.get(FORECAST_URL, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    return data["current"], data.get("utc_offset_seconds", 0)


def format_offset(offset_seconds: int) -> str:
    """Преобразует смещение в секундах в строку вида UTC+03:00."""
    sign = "+" if offset_seconds >= 0 else "-"
    offset_seconds = abs(offset_seconds)
    hours, remainder = divmod(offset_seconds, 3600)
    minutes = remainder // 60
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def format_iso_with_offset(local_time_str: str, offset_seconds: int) -> str:
    """Добавляет смещение UTC к локальному времени в формате ISO 8601."""
    # local_time_str приходит как '2026-12-15T03:45' (без секунд и смещения)
    dt = datetime.fromisoformat(local_time_str)
    tz = timezone(timedelta(seconds=offset_seconds))
    return dt.replace(tzinfo=tz).isoformat()


def main():
    city_name = input("Введите название города: ").strip()

    if not city_name:
        print("Название города не может быть пустым.")
        return

    # 1. Получаем координаты и часовой пояс
    try:
        location = get_location(city_name)
    except requests.exceptions.RequestException as e:
        print(f"Ошибка запроса координат: {e}")
        return
    except (KeyError, ValueError) as e:
        print(f"Ошибка обработки ответа геокодера: {e}")
        return

    if location is None:
        print(f"Город «{city_name}» не найден.")
        return

    latitude, longitude, timezone_name, display_name = location

    print(f"\nКоординаты: {display_name}")
    print(f"  Широта:  {latitude}")
    print(f"  Долгота: {longitude}")
    print(f"  Часовой пояс: {timezone_name}")  # смещение добавим после ответа о погоде

    # 2. Получаем погоду и смещение UTC
    try:
        current, utc_offset = get_weather(latitude, longitude, timezone_name)
    except requests.exceptions.RequestException as e:
        print(f"\nОшибка запроса погоды: {e}")
        return
    except (KeyError, ValueError) as e:
        print(f"\nОшибка обработки ответа о погоде: {e}")
        return

    offset_str = format_offset(utc_offset)
    iso_time = format_iso_with_offset(current["time"], utc_offset)

    print(f"  Смещение UTC: {offset_str}")
    print(f"\nТекущая погода: {display_name}")
    print(f"  Температура: {current['temperature_2m']} °C")
    print(f"  Ощущается как: {current['apparent_temperature']} °C")
    print(f"  Влажность: {current['relative_humidity_2m']} %")
    print(f"  Ветер: {current['wind_speed_10m']} км/ч")
    print(f"  Время замера (местное): {current['time']}")
    print(f"  Время замера (ISO 8601): {iso_time}")


if __name__ == "__main__":
    main()