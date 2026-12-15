import requests


def get_coordinates(city_name: str):
    """Возвращает (широту, долготу) для города по его названию."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": city_name,
        "count": 1,  # Нам нужен только лучший результат
        "language": "ru",  # Язык ответа
        "format": "json",
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    if not data.get("results"):
        return None

    city = data["results"][0]
    return city["latitude"], city["longitude"]


def main():
    city_name = input("Введите название города: ").strip()

    if not city_name:
        print("Название города не может быть пустым.")
        return

    try:
        coords = get_coordinates(city_name)
    except requests.exceptions.RequestException as e:
        print(f"Ошибка запроса: {e}")
        return
    except (KeyError, ValueError) as e:
        print(f"Ошибка обработки ответа: {e}")
        return

    if coords:
        latitude, longitude = coords
        print(f"Координаты города {city_name}:")
        print(f"  Широта:  {latitude}")
        print(f"  Долгота: {longitude}")
    else:
        print(f"Город «{city_name}» не найден.")


if __name__ == "__main__":
    main()