import pytest

from mandi import bot
from mandi.bot import ApiError, format_forecast, is_hindi, parse, reply

MARKETS = {"onion": ["indore", "mandsaur", "ratlam", "ujjain"], "tomato": ["petlawadfv", "sehorefv"],
           "wheat": ["indore", "ujjain"]}

FC = {"crop": "onion", "market": "indore", "horizon_days": 3, "as_of": "2026-12-22",
      "target_date": "2026-12-25", "last_price": 1632.0, "unit": "INR per quintal",
      "forecast": {"p10": 1320.9, "p50": 1887.4, "p90": 2276.3}, "model": "ma7", "degraded": False,
      "evidence": {"vs_best_baseline": 0.98, "backtest_wape": 0.17, "interval_coverage": 0.86,
                   "backtest_rows": 1623},
      "data_age_days": 3, "warnings": []}


class FakeApi:
    base = "http://fake-api"

    def __init__(self, fc=FC, error=None):
        self.fc, self.error, self.calls = fc, error, []

    def markets(self, crop):
        if self.error and self.error.status >= 500:
            raise self.error
        return MARKETS[crop]

    def forecast(self, crop, market, horizon):
        self.calls.append((crop, market, horizon))
        if self.error:
            raise self.error
        return self.fc


def _p(text):
    return parse(text, lambda c: MARKETS.get(c, []))


@pytest.mark.parametrize("text,crop,market,h", [
    ("onion indore 3 days", "onion", "indore", 3),
    ("pyaz indore 3 din", "onion", "indore", 3),
    ("प्याज़ इंदौर कल", "onion", "indore", 1),
    ("प्याज इंदौर कल", "onion", "indore", 1),
    ("gehu ujjain hafta", "wheat", "ujjain", 7),
    ("गेहूं उज्जैन हफ्ते", "wheat", "ujjain", 7),
    ("Onion Mandsaur 2 days", "onion", "mandsaur", 3),         # 2 -> next supported horizon
    ("pyaz ratlam 30 din", "onion", "ratlam", 7),              # capped at the longest horizon
    ("tamatar petlawad", "tomato", "petlawadfv", None),        # prefix of the real market key
    ("onoin indore", None, None, None),                        # crop typo is not guessed
    ("pyaz indoor 3", "onion", "indore", 3),                   # market typo is
])
def test_parse(text, crop, market, h):
    q = _p(text)
    assert (q["crop"], q["market"], q["horizon"]) == (crop, market, h)


def test_language_detection():
    assert is_hindi("प्याज इंदौर") and not is_hindi("pyaz indore")


def test_english_reply_has_price_range_error_and_disclaimer():
    api = FakeApi()
    out = reply("onion indore 3 days", api)
    assert api.calls == [("onion", "indore", 3)]
    assert "₹1,887" in out and "₹1,321 – ₹2,276" in out and "about 17%" in out and "not a guarantee" in out
    assert "22 Dec" in out and "25 Dec" in out and "3 days ahead" in out


def test_hindi_question_gets_a_hindi_answer():
    out = reply("प्याज़ इंदौर 3 दिन", FakeApi())
    assert is_hindi(out) and "₹1,887" in out and "गारंटी नहीं" in out and "दिसंबर" in out


def test_roman_hindi_gets_english_answer_and_default_horizon_is_one_day():
    api = FakeApi()
    out = reply("pyaz indore", api)
    assert api.calls == [("onion", "indore", 1)] and not is_hindi(out)


def test_missing_crop_or_market_asks_instead_of_guessing():
    api = FakeApi()
    assert "Which crop" in reply("indore 3 days", api)
    q = reply("onion 3 days", api)
    assert "Which market" in q and "Mandsaur" in q and not api.calls
    assert "कौन सी मंडी" in reply("प्याज 3 दिन", api)


def test_help_and_greeting():
    assert "onion indore" in reply("/start", FakeApi())
    assert "Hello" not in reply("hi", FakeApi()) and "Crops" in reply("hi", FakeApi())
    assert "फसलें" in reply("नमस्ते", FakeApi())


def test_warnings_are_shown_and_translated():
    fc = {**FC, "warnings": ["latest report is 7 days old; the forecast is relative to that date"]}
    assert "⚠ latest report is 7 days old" in reply("onion indore", FakeApi(fc))
    assert "7 दिन पुराना" in reply("प्याज इंदौर", FakeApi(fc))


def test_interval_missing_for_a_baseline_is_handled():
    fc = {**FC, "forecast": {"p10": None, "p50": 1700.0, "p90": None}}
    out = format_forecast(fc, False)
    assert "Likely range" not in out and "₹1,700" in out


def test_service_errors_become_friendly_messages():
    assert "not available" in reply("onion indore", FakeApi(error=ApiError(503, "down")))
    assert "सेवा उपलब्ध नहीं" in reply("प्याज इंदौर", FakeApi(error=ApiError(503, "down")))
    assert "not enough price history" in reply("onion indore", FakeApi(error=ApiError(422, "x")))
    assert "could not" in reply("onion indore", FakeApi(error=ApiError(400, "horizon must be one of [1, 3, 7] days")))


def test_token_is_never_echoed_in_errors():
    tg = bot.Telegram("123:SECRET")
    assert "SECRET" not in tg._redact("failed: https://api.telegram.org/bot123:SECRET/getMe")


def test_polling_loop_answers_messages_and_advances_the_offset(monkeypatch):
    sent, polls = [], []

    class Resp:
        def __init__(self, result):
            self._r = result

        def json(self):
            return {"ok": True, "result": self._r}

    script = iter([
        [{"update_id": 10, "message": {"chat": {"id": 7}, "text": "onion indore 3 days"}},
         {"update_id": 11, "message": {"chat": {"id": 7}}}],                       # no text: ignored
    ])

    def fake_post(url, json=None, timeout=None):
        method = url.rsplit("/", 1)[1]
        if method == "getMe":
            return Resp({"username": "mandi_test_bot"})
        if method == "getUpdates":
            polls.append(dict(json))
            try:
                return Resp(next(script))
            except StopIteration:
                raise KeyboardInterrupt
        if method == "sendMessage":
            sent.append(json)
            return Resp({})

    monkeypatch.setattr(bot.requests, "post", fake_post)
    logs = []
    with pytest.raises(KeyboardInterrupt):
        bot.run("123:TOKEN", api=FakeApi(), poll_timeout=1, out=logs.append)
    assert len(sent) == 1 and sent[0]["chat_id"] == 7 and "₹1,887" in sent[0]["text"]
    assert "offset" not in polls[0] and polls[0]["timeout"] == 1      # first poll has no offset
    assert polls[1]["offset"] == 12                                   # then past the last update
    assert logs and "mandi_test_bot" in logs[0] and not any("TOKEN" in l for l in logs)


@pytest.mark.parametrize("token,expect", [
    ("123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1", None),
    ("123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw", "does not look like"),      # one character short
    ("bot123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1", "starts with 'bot'"),
    (' 123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1', "spaces or quote"),
    ('"123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1"', "spaces or quote"),
])
def test_token_problem(token, expect):
    got = bot.token_problem(token)
    assert (got is None) if expect is None else (expect in got)
    assert token.strip('"\' ') not in (got or "")                     # never echoes the token


def test_main_explains_an_unauthorized_token(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1")
    monkeypatch.chdir(tmp_path)                                       # no .env here

    def refuse(*a, **k):
        raise RuntimeError("telegram getMe refused: Unauthorized")

    monkeypatch.setattr(bot, "run", refuse)
    assert bot.main([]) == 1
    out = capsys.readouterr().out
    assert "Unauthorized" in out and "BotFather" in out and "AAHdq" not in out


def test_dotenv_beats_a_stale_environment_variable(monkeypatch, tmp_path, capsys):
    good = "123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1"
    stale = "987654321:BBHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw9"
    (tmp_path / ".env").write_text(f"OTHER=1\nTELEGRAM_BOT_TOKEN={good}\n")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", stale)
    monkeypatch.chdir(tmp_path)
    used = []
    monkeypatch.setattr(bot, "run", lambda token, *a, **k: used.append(token))
    assert bot.main([]) == 0
    out = capsys.readouterr().out
    assert used == [good]
    assert "different value" in out and "length 45" in out and good not in out and stale not in out


def test_missing_env_file_and_variable_is_reported(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    assert bot.main([]) == 1 and "not set" in capsys.readouterr().out
