import requests

# Координаты Москвы
LATITUDE = 55.7558
LONGITUDE = 37.6173

# Параметры запроса к Open-Meteo
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
    "timezone": "Europe/Moscow",
}

url = "https://api.open-meteo.com/v1/forecast"

try:
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()  # Проверка на ошибки HTTP
    data = response.json()

    current = data["current"]
    print("Погода в Москве (Open-Meteo):")
    print(f"  Температура: {current['temperature_2m']} °C")
    print(f"  Ощущается как: {current['apparent_temperature']} °C")
    print(f"  Влажность: {current['relative_humidity_2m']} %")
    print(f"  Ветер: {current['wind_speed_10m']} км/ч")
    print(f"  Время замера: {current['time']}")

except requests.exceptions.RequestException as e:
    print(f"Ошибка запроса: {e}")
except (KeyError, ValueError) as e:
    print(f"Ошибка обработки ответа: {e}")