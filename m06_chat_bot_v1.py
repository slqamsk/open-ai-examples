"""
Консольный чат-бот с историей диалога.
Работает через OpenAI-совместимый API (локальный Ollama по умолчанию,
переключение на Yandex AI Studio — в блоке настроек ниже).

Лог: chat_bot.log (JSON Lines — одна строка = одно событие, полный JSON без обработки).
"""

from openai import OpenAI
import json
import jsonschema          # оставлен для совместимости с курсовыми примерами
import os
from dotenv import load_dotenv
import time
import datetime
import urllib.request
import urllib.parse

# ============================================================================
# НАСТРОЙКИ ПОДКЛЮЧЕНИЯ
# ============================================================================

# --- Локальный Ollama (по умолчанию) ---
API_KEY = "ollama"
MODEL = "qwen2.5:3b"
BASE_URL = "http://localhost:11434/v1"

# --- Yandex AI Studio: раскомментировать блок ниже и закомментировать блок выше ---
# load_dotenv()
# API_KEY = os.getenv("YANDEX_API_KEY")
# YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")
# if not API_KEY or not YANDEX_FOLDER_ID:
#     print("Ошибка: Не заданы переменные окружения YANDEX_API_KEY / YANDEX_FOLDER_ID в .env")
#     raise SystemExit(1)
# MODEL = f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest"
# BASE_URL = "https://ai.api.cloud.yandex.net/v1"
# REASONING_EFFORT = None  # для Yandex может потребоваться None

load_dotenv()  # безвредно: если .env нет — ничего не произойдёт; готово к переключению на Yandex

# --- Параметры генерации по умолчанию ---
TEMPERATURE = 0.2
MAX_TOKENS = 1000
REASONING_EFFORT = "none"  # как в курсовых примерах; для Yandex может потребоваться None

# --- Логирование ---
LOG_FILE = "chat_bot.log"
DIALOGS_DIR = "dialogs"
SESSION_ID = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

# --- Известные лимиты контекста (для предупреждения о приближении переполнения) ---
CONTEXT_LIMITS = {
    "qwen2.5:3b": 32768,
    "llama3.2:3b": 131072,
    "qwen2.5-coder:7b": 32768,
}

HELP_TEXT = """
Доступные команды:
  /help                 — эта справка
  /exit, /quit          — выйти (Ctrl+C тоже работает)
  /clear                — очистить историю (system prompt остаётся)
  /system <текст>       — задать новый системный промпт (история очищается)
  /system               — показать текущий системный промпт
  /model <имя>          — переключить модель (история сохраняется)
  /model                — показать текущую модель
  /model list           — список доступных моделей Ollama
  /temp <число>         — изменить temperature
  /temp                 — показать текущую temperature
  /history              — показать историю сообщений
  /save <имя>           — сохранить диалог в dialogs/<имя>.json
  /load <имя>           — загрузить диалог
  /stats                — статистика использования токенов за сессию
"""

# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================

def log_event(event, **fields):
    """Записать событие в chat_bot.log в формате JSON Lines (полный JSON без обработки)."""
    record = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "session": SESSION_ID,
        "event": event,
    }
    record.update(fields)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================================
# РАБОТА С МОДЕЛЯМИ OLLAMA
# ============================================================================

def get_ollama_models(base_url):
    """Вернуть список моделей из локального Ollama. Если сервер недоступен — []."""
    try:
        p = urllib.parse.urlparse(base_url)
        host = f"{p.scheme}://{p.netloc}"
        with urllib.request.urlopen(f"{host}/api/tags", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def choose_model(default_model, base_url):
    """Диалог выбора модели при старте."""
    models = get_ollama_models(base_url)
    if not models:
        print(f"Список моделей Ollama недоступен. Использую по умолчанию: {default_model}")
        return default_model

    print("\nДоступные модели Ollama:")
    for i, m in enumerate(models, 1):
        marker = "   ← по умолчанию" if m == default_model else ""
        print(f"  {i}. {m}{marker}")
    print("  0. Ввести имя вручную")

    while True:
        try:
            choice = input("Выбор модели [Enter = по умолчанию]: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return default_model
        if choice == "":
            return default_model
        if choice == "0":
            name = input("Имя модели: ").strip()
            if name:
                return name
            continue
        try:
            idx = int(choice)
            if 1 <= idx <= len(models):
                return models[idx - 1]
            print("Нет такой модели в списке.")
        except ValueError:
            print("Введите число или 0.")


def ask_system_prompt():
    """Запросить системный промпт при старте."""
    print("\nСистемный промпт (Enter = «Ты — QA-инженер»):")
    try:
        sp = input("> ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        sp = ""
    return sp or "Ты — QA-инженер"


# ============================================================================
# СОХРАНЕНИЕ / ЗАГРУЗКА ДИАЛОГОВ
# ============================================================================

def save_dialog(name, messages, model, system_prompt):
    os.makedirs(DIALOGS_DIR, exist_ok=True)
    path = os.path.join(DIALOGS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "model": model,
            "system_prompt": system_prompt,
            "messages": messages,
        }, f, ensure_ascii=False, indent=2)
    return path


def load_dialog(name):
    path = os.path.join(DIALOGS_DIR, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# СВОДКА
# ============================================================================

def print_summary(stats):
    print("\n" + "=" * 60)
    print("ИТОГИ СЕССИИ")
    print("=" * 60)
    print(f"Запросов:                {stats['requests']}")
    print(f"Ошибок:                  {stats['errors']}")
    print(f"Токенов промпт:          {stats['prompt_tokens']}")
    print(f"Токенов генерация:       {stats['completion_tokens']}")
    print(f"Токенов всего:           {stats['total_tokens']}")


# ============================================================================
# ОСНОВНОЙ ЦИКЛ
# ============================================================================

def main():
    print("=" * 60)
    print("КОНСОЛЬНЫЙ ЧАТ-БОТ (Ollama / OpenAI-совместимый API)")
    print("=" * 60)

    model = choose_model(MODEL, BASE_URL)
    system_prompt = ask_system_prompt()

    try:
        client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    except Exception as e:
        print(f"Не удалось создать клиент OpenAI: {type(e).__name__}: {e}")
        log_event("error", error_type="ClientInitError", error_message=str(e))
        raise SystemExit(1)

    messages = [{"role": "system", "content": system_prompt}]
    stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "total_tokens": 0, "errors": 0}
    temperature = TEMPERATURE
    max_tokens = MAX_TOKENS

    log_event(
        "session_start",
        model=model,
        base_url=BASE_URL,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=REASONING_EFFORT,
    )

    print()
    print("Команды: /help  (список), /exit (выход), /clear, /system, /model, /temp,")
    print("         /history, /save, /load, /stats")
    print("Выход: Ctrl+C или /exit")

    exit_reason = "user_exit"

    try:
        while True:
            try:
                user_input = input("\nВы: ").strip()
            except EOFError:
                exit_reason = "EOF"
                print()
                break

            if not user_input:
                continue

            # ------------------------------------------------------------------
            # КОМАНДЫ
            # ------------------------------------------------------------------
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                name = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if name in ("/exit", "/quit"):
                    exit_reason = "user_exit"
                    break

                elif name == "/help":
                    print(HELP_TEXT)

                elif name == "/clear":
                    messages = [{"role": "system", "content": system_prompt}]
                    print("История очищена. Системный промпт сохранён.")
                    log_event("command", command="/clear")

                elif name == "/system":
                    if not arg:
                        print(f"Текущий системный промпт: {system_prompt}")
                    else:
                        system_prompt = arg
                        messages = [{"role": "system", "content": system_prompt}]
                        print("Системный промпт обновлён. История очищена.")
                        log_event("command", command="/system",
                                  new_system_prompt=system_prompt)

                elif name == "/model":
                    if not arg:
                        print(f"Текущая модель: {model}")
                    elif arg == "list":
                        lst = get_ollama_models(BASE_URL)
                        if not lst:
                            print("Список моделей недоступен.")
                        else:
                            for m in lst:
                                print(f"  - {m}")
                    else:
                        model = arg
                        print(f"Модель переключена: {model}. История сохранена.")
                        log_event("command", command="/model", new_model=model)

                elif name == "/temp":
                    if not arg:
                        print(f"Текущая temperature: {temperature}")
                    else:
                        try:
                            temperature = float(arg)
                            print(f"Temperature установлена: {temperature}")
                            log_event("command", command="/temp",
                                      new_temperature=temperature)
                        except ValueError:
                            print("Неверное значение. Ожидается число, например 0.2")

                elif name == "/history":
                    if len(messages) <= 1:
                        print("История пуста.")
                    else:
                        for i, m in enumerate(messages):
                            print(f"[{i}] {m['role']}: {m['content']}")

                elif name == "/save":
                    if not arg:
                        print("Использование: /save <имя>")
                    else:
                        path = save_dialog(arg, messages, model, system_prompt)
                        print(f"Сохранено: {path}")
                        log_event("command", command="/save",
                                  name=arg, path=path)

                elif name == "/load":
                    if not arg:
                        print("Использование: /load <имя>")
                    else:
                        data = load_dialog(arg)
                        if data is None:
                            print(f"Диалог не найден: {arg}")
                        else:
                            messages = data["messages"]
                            if "system_prompt" in data:
                                system_prompt = data["system_prompt"]
                            print(f"Загружено сообщений: {len(messages)}")
                            log_event("command", command="/load",
                                      name=arg, messages_count=len(messages))

                elif name == "/stats":
                    print(json.dumps(stats, ensure_ascii=False, indent=2))

                else:
                    print(f"Неизвестная команда: {name}. /help для справки.")

                continue

            # ------------------------------------------------------------------
            # ОТПРАВКА ЗАПРОСА В LLM
            # ------------------------------------------------------------------
            messages.append({"role": "user", "content": user_input})

            request_params = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_effort": REASONING_EFFORT,
            }

            log_event("request", **request_params)

            t0 = time.perf_counter()
            try:
                response = client.chat.completions.create(**request_params)

            except Exception as e:
                duration_ms = int((time.perf_counter() - t0) * 1000)
                stats["errors"] += 1
                err_type = type(e).__name__
                err_msg = str(e)
                is_overflow = any(k in err_msg.lower() for k in
                                  ["context", "too long", "maximum",
                                   "exceed", "token limit"])
                log_event(
                    "error",
                    error_type=err_type,
                    error_message=err_msg,
                    duration_ms=duration_ms,
                    is_overflow=is_overflow,
                )
                if is_overflow:
                    print(f"⚠ Возможное переполнение контекста: "
                          f"{err_type}: {err_msg}")
                    print("  Рекомендация: /clear (очистить историю) "
                          "или /system <новый промпт>.")
                else:
                    print(f"Ошибка API: {err_type}: {err_msg}")
                messages.pop()  # откатить последнее user-сообщение
                continue

            # ------------------------------------------------------------------
            # УСПЕШНЫЙ ОТВЕТ
            # ------------------------------------------------------------------
            duration_ms = int((time.perf_counter() - t0) * 1000)
            choice = response.choices[0]
            content = choice.message.content
            finish_reason = choice.finish_reason
            usage = response.usage

            messages.append({"role": "assistant", "content": content})

            stats["requests"] += 1
            stats["prompt_tokens"] += usage.prompt_tokens
            stats["completion_tokens"] += usage.completion_tokens
            stats["total_tokens"] += usage.total_tokens

            log_event(
                "response",
                id=response.id,
                model=response.model,
                content=content,  # ПОЛНЫЙ текст ответа
                finish_reason=finish_reason,
                duration_ms=duration_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cumulative=dict(stats),
            )

            print()
            print(f"Ассистент: {content}")

            # --- Предупреждение: ответ обрезан по лимиту токенов ---
            if finish_reason == "length":
                print(f"⚠ Ответ обрезан по max_tokens={max_tokens}. "
                      f"Увеличьте MAX_TOKENS в начале файла "
                      f"или сократите историю (/clear).")
                log_event("warning", kind="finish_reason_length",
                          max_tokens=max_tokens)

            # --- Предупреждение: ответ отфильтрован ---
            elif finish_reason == "content_filter":
                print("⚠ Ответ отфильтрован content_filter.")
                log_event("warning", kind="finish_reason_content_filter")

            # --- Предупреждение: контекст почти заполнен ---
            ctx_limit = CONTEXT_LIMITS.get(model)
            if ctx_limit and usage.prompt_tokens > ctx_limit * 0.8:
                pct = 100.0 * usage.prompt_tokens / ctx_limit
                print(f"⚠ Контекст заполнен на {pct:.0f}% "
                      f"({usage.prompt_tokens}/{ctx_limit} токенов). "
                      f"Возможно переполнение в ближайших запросах.")
                log_event(
                    "warning",
                    kind="context_near_full",
                    prompt_tokens=usage.prompt_tokens,
                    context_limit=ctx_limit,
                    percent=round(pct, 1),
                )

    except KeyboardInterrupt:
        exit_reason = "KeyboardInterrupt"
        print()

    finally:
        log_event("session_end", reason=exit_reason, **stats)
        print_summary(stats)


if __name__ == "__main__":
    main()