SELF — Gemini API key rotation (V8, ключи из разных Google Cloud проектов)

Настройка обновлена так, чтобы каждый активный Gemini API key соответствовал отдельному Google Cloud project/quota pool.

Сейчас настроено 6 ключей из 6 разных проектов:
1) Default Gemini Project — gen-lang-client-0800965138
2) Gemini Project6767 — gen-lang-client-0564005168
3) Gemini Project1212 — gen-lang-client-0425017568
4) Gemini Project8 — gen-lang-client-0609021725
5) Gemini Project6 — gen-lang-client-0561911405
6) Gemini Projectkk — gen-lang-client-0550976793

Полные ключи находятся только в .env и в этом README намеренно НЕ дублируются.

Логика ротации:
- SELF начинает с первого доступного проекта.
- При кратковременном 429/5xx используется retry/backoff.
- Если ошибка распознана как исчерпание дневной квоты, текущий PROJECT ставится на cooldown до следующего Pacific midnight.
- После этого SELF переключается на ключ другого проекта.
- Поскольку все 6 ключей принадлежат разным проектам, дневная квота одного проекта не блокирует остальные.
- После ежедневного reset проект автоматически снова считается доступным.
- 401/403 отключают только конкретный ключ, а не остальные проекты.

Статус:
GET /gemini/key-rotation/status

Endpoint показывает маски ключей, project ID, active/available/cooldown и не раскрывает полные ключи.

Важно для исследования:
state сохраняется в memory_data/gemini_key_state.json, поэтому перезапуск backend не заставляет повторно использовать проект, уже поставленный на дневной cooldown.
