"""Telegram bot (Hindi / English) on top of the forecast API.

    set TELEGRAM_BOT_TOKEN in .env, start the API, then:   python -m mandi.bot

Ask in free text, Devanagari or Roman:
    onion indore 3 days        pyaz indore 3 din        प्याज़ इंदौर कल        गेहूं उज्जैन हफ्ते
Replies in Hindi when the message contains Devanagari, otherwise English. The bot never computes a
forecast itself; it parses the question, calls GET /forecast, and words the answer, including the
range and typical error so nobody mistakes a forecast for a promise.
"""
from __future__ import annotations

import datetime as dt
import difflib
import os
import re
import time
import unicodedata

import requests

SUPPORTED_HORIZONS = (1, 3, 7)

# ---- vocabulary --------------------------------------------------------------------------------
def _norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text).casefold()
    t = t.replace("\u093c", "").replace("\u0901", "\u0902")      # drop nukta, chandrabindu -> anusvara
    return re.sub(r"[^\w\u0900-\u097f]+", " ", t).strip()


_CROP_WORDS = {
    "onion": "onion pyaz pyaaz pyaj pyas प्याज पियाज",
    "wheat": "wheat gehu gehun genhu gahu गेहूं गेहूँ गेंहू गेहु",
    "gram": "gram chana chane चना चने",
    "soybean": "soybean soyabean soya soyabin सोयाबीन सोया",
    "potato": "potato aloo aalu alu आलू",
    "tomato": "tomato tamatar tamaatar टमाटर",
}
CROPS = {_norm(w): crop for crop, words in _CROP_WORDS.items() for w in words.split()}

_MARKET_HI = {
    "indore": "इंदौर", "ujjain": "उज्जैन", "ratlam": "रतलाम", "mandsaur": "मंदसौर", "neemuch": "नीमच",
    "dewas": "देवास", "bhopal": "भोपाल", "sehore": "सीहोर", "harda": "हरदा", "shujalpur": "शुजालपुर",
    "sailana": "सैलाना", "narsinghgarh": "नरसिंहगढ़", "damoh": "दमोह", "morena": "मुरैना", "porsa": "पोरसा",
    "badwani": "बड़वानी", "manawar": "मनावर", "petlawad": "पेटलावद", "khargone": "खरगोन",
    "khandwa": "खंडवा", "sagar": "सागर", "vidisha": "विदिशा", "jabalpur": "जबलपुर", "gwalior": "ग्वालियर",
    "rewa": "रीवा", "satna": "सतना", "dhar": "धार", "shajapur": "शाजापुर", "agar": "आगर",
}
MARKET_FROM_HI = {_norm(hi): en for en, hi in _MARKET_HI.items()}

_HORIZON_WORDS = {"kal": 1, "tomorrow": 1, "कल": 1, "parso": 3, "परसों": 3, "parson": 3,
                  "hafta": 7, "hafte": 7, "week": 7, "हफ्ता": 7, "हफ्ते": 7, "सप्ताह": 7}
_HORIZON_WORDS = {_norm(k): v for k, v in _HORIZON_WORDS.items()}
_DAY_UNITS = {"din", "day", "days", "दिन", "d"}
_GREET = {"hi", "hello", "hey", "start", "help", "namaste", "namaskar", "नमस्ते", "नमस्कार", "मदद", "madad"}

_MONTHS_EN = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_MONTHS_HI = "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
_CROP_HI = {"onion": "प्याज़", "wheat": "गेहूं", "gram": "चना", "soybean": "सोयाबीन",
            "potato": "आलू", "tomato": "टमाटर"}


def is_hindi(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097f]", text))


# ---- parsing -----------------------------------------------------------------------------------
def parse_horizon(tokens: list[str]) -> int | None:
    """Requested days -> nearest supported horizon at or above it (capped at the longest)."""
    want = None
    for i, t in enumerate(tokens):
        if t in _HORIZON_WORDS:
            want = _HORIZON_WORDS[t]
        elif t.isdigit() and i + 1 < len(tokens) and tokens[i + 1] in _DAY_UNITS:
            want = int(t)
        elif re.fullmatch(r"\d+d", t):
            want = int(t[:-1])
    if want is None:
        nums = [int(t) for t in tokens if t.isdigit() and 1 <= int(t) <= 30]
        want = nums[0] if nums else None
    if want is None:
        return None
    return next((h for h in SUPPORTED_HORIZONS if h >= want), SUPPORTED_HORIZONS[-1])


def match_market(tokens: list[str], markets: list[str]) -> str | None:
    cands = [MARKET_FROM_HI.get(t, t) for t in tokens]
    for t in cands:                                              # exact
        if t in markets:
            return t
    for t in cands:                                              # "petlawad" -> "petlawadfv"
        if len(t) >= 4:
            hits = [m for m in markets if m.startswith(t)]
            if len(hits) == 1:
                return hits[0]
    for t in cands:                                              # typos
        if len(t) >= 5:
            close = difflib.get_close_matches(t, markets, n=1, cutoff=0.8)
            if close:
                return close[0]
    return None


def parse(text: str, markets_for) -> dict:
    """{'crop','market','horizon'} (None where not found). markets_for(crop) -> list of market keys."""
    tokens = _norm(text).split()
    crop = next((CROPS[t] for t in tokens if t in CROPS), None)
    market = match_market(tokens, markets_for(crop)) if crop else None
    return {"crop": crop, "market": market, "horizon": parse_horizon(tokens),
            "greeting": bool(tokens) and tokens[0] in _GREET and crop is None}


# ---- wording -----------------------------------------------------------------------------------
def _inr(v: float) -> str:
    return f"₹{v:,.0f}"


def _date(iso: str, hi: bool) -> str:
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {(_MONTHS_HI if hi else _MONTHS_EN)[d.month - 1]}"


def _title(s: str) -> str:
    return s.replace("_", " ").title()


HELP_EN = ("Ask me a mandi price forecast for Madhya Pradesh, for example:\n"
           "  onion indore 3 days\n  wheat ujjain tomorrow\n  gram damoh week\n"
           "Crops: onion, wheat, gram, soybean, potato, tomato. Horizons: 1, 3 or 7 days.\n"
           "Forecasts are estimates, not guarantees.")
HELP_HI = ("मध्य प्रदेश की मंडी का भाव अनुमान पूछिए, जैसे:\n"
           "  प्याज इंदौर 3 दिन\n  गेहूं उज्जैन कल\n  चना दमोह हफ्ते\n"
           "फसलें: प्याज, गेहूं, चना, सोयाबीन, आलू, टमाटर। अवधि: 1, 3 या 7 दिन।\n"
           "यह सिर्फ अनुमान है, गारंटी नहीं।")


def _warning(w: str, hi: bool) -> str:
    if not hi:
        return w
    if "days old" in w:
        n = re.search(r"(\d+) days old", w)
        return f"सबसे ताज़ा भाव {n.group(1) if n else ''} दिन पुराना है"
    if "already passed" in w:
        return "जिस तारीख का अनुमान है वह निकल चुकी है; भाव का डेटा पुराना है"
    if "outlier" in w:
        return "सबसे ताज़ा भाव असामान्य लग रहा है, इसलिए अनुमान कम भरोसेमंद है"
    if "unavailable" in w:
        return "सामान्य मॉडल उपलब्ध नहीं है, सरल तरीके से अनुमान लगाया गया है"
    return w


def format_forecast(f: dict, hi: bool) -> str:
    p, ev = f["forecast"], f["evidence"]
    crop, market = f["crop"], _title(f["market"])
    days = f["horizon_days"]
    err = f"{ev['backtest_wape']:.0%}"
    cov = ev.get("interval_coverage")
    if hi:
        lines = [f"{_CROP_HI.get(crop, crop)} – {market}",
                 f"आख़िरी भाव ({_date(f['as_of'], True)}): {_inr(f['last_price'])}/क्विंटल",
                 f"{_date(f['target_date'], True)} ({days} दिन बाद) का अनुमान: {_inr(p['p50'])}"]
        if p["p10"] is not None:
            lines.append(f"संभावित दायरा: {_inr(p['p10'])} – {_inr(p['p90'])}"
                         + (" (लगभग 5 में से 4 बार भाव इसी में रहा)" if cov and cov >= 0.7 else ""))
        lines.append(f"पिछले परीक्षण में औसत चूक लगभग {err}")
        lines += [f"⚠ {_warning(w, True)}" for w in f["warnings"]]
        lines.append("यह अनुमान है, गारंटी नहीं।")
    else:
        lines = [f"{_title(crop)} – {market}",
                 f"Last price ({_date(f['as_of'], False)}): {_inr(f['last_price'])}/quintal",
                 f"Forecast for {_date(f['target_date'], False)} ({days} day{'s' if days > 1 else ''} ahead): {_inr(p['p50'])}"]
        if p["p10"] is not None:
            lines.append(f"Likely range: {_inr(p['p10'])} – {_inr(p['p90'])}"
                         + (" (held about 4 times in 5 in testing)" if cov and cov >= 0.7 else ""))
        lines.append(f"Typical error in testing: about {err}")
        lines += [f"⚠ {_warning(w, False)}" for w in f["warnings"]]
        lines.append("This is an estimate, not a guarantee.")
    return "\n".join(lines)


# ---- API client + conversation -----------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Api:
    def __init__(self, base: str | None = None, timeout: float = 15):
        self.base = (base or os.getenv("MANDI_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, **params):
        try:
            r = requests.get(self.base + path, params=params, timeout=self.timeout)
        except requests.RequestException as e:
            raise ApiError(503, f"forecast service unreachable ({type(e).__name__})") from None
        if r.status_code != 200:
            raise ApiError(r.status_code, (r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text)[:300])
        return r.json()

    def markets(self, crop: str) -> list[str]:
        return self._get("/markets", crop=crop)["markets"]

    def forecast(self, crop: str, market: str, horizon: int) -> dict:
        return self._get("/forecast", crop=crop, market=market, horizon=horizon)


def reply(text: str, api) -> str:
    hi = is_hindi(text)
    text = text.strip()
    if not text or text.lower().lstrip("/").split("@")[0] in ("start", "help"):
        return HELP_HI if hi else HELP_EN
    cache: dict[str, list[str]] = {}

    def markets_for(crop):
        if crop not in cache:
            cache[crop] = api.markets(crop)
        return cache[crop]

    try:
        q = parse(text, markets_for)
        if q["greeting"]:
            return HELP_HI if hi else HELP_EN
        if q["crop"] is None:
            return ("कौन सी फसल? जैसे: प्याज इंदौर 3 दिन" if hi else
                    "Which crop? For example: onion indore 3 days (onion, wheat, gram, soybean, potato, tomato)")
        if q["market"] is None:
            names = ", ".join(_title(m) for m in markets_for(q["crop"]))
            return (f"कौन सी मंडी? {_CROP_HI[q['crop']]} के लिए उपलब्ध: {names}" if hi else
                    f"Which market? Available for {q['crop']}: {names}")
        return format_forecast(api.forecast(q["crop"], q["market"], q["horizon"] or 1), hi)
    except ApiError as e:
        if e.status >= 500:
            return ("अभी सेवा उपलब्ध नहीं है, थोड़ी देर बाद कोशिश करें।" if hi else
                    "The forecast service is not available right now, please try again shortly.")
        if e.status == 422:
            return ("इस मंडी के लिए अभी पर्याप्त भाव इतिहास नहीं है।" if hi else
                    "There is not enough price history for that market yet.")
        return ("यह जानकारी नहीं मिली।" if hi else f"Sorry, I could not do that: {e.message}")


# ---- Telegram transport ------------------------------------------------------------------------
class Telegram:
    def __init__(self, token: str):
        self.token = token
        self.base = f"https://api.telegram.org/bot{token}"

    def _redact(self, s: str) -> str:
        return s.replace(self.token, "<token>")

    def call(self, method: str, http_timeout: float = 40, **params):
        params = {k: v for k, v in params.items() if v is not None}
        try:
            r = requests.post(f"{self.base}/{method}", json=params, timeout=http_timeout)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            raise RuntimeError(self._redact(f"telegram {method} failed: {type(e).__name__}: {e}")) from None
        if not data.get("ok"):
            raise RuntimeError(self._redact(f"telegram {method} refused: {data.get('description')}"))
        return data["result"]


def run(token: str, api=None, poll_timeout: int = 30, out=print) -> None:
    tg, api, offset, failures = Telegram(token), api or Api(), None, 0
    me = tg.call("getMe")
    out(f"bot @{me.get('username')} is up; asking {api.base}. Ctrl+C to stop.")
    while True:
        try:
            updates = tg.call("getUpdates", http_timeout=poll_timeout + 10, offset=offset, timeout=poll_timeout)
            failures = 0
        except RuntimeError as e:
            failures += 1
            out(f"{e} (retry {failures})")
            time.sleep(min(60, 2 ** failures))
            continue
        for u in updates:
            offset = u["update_id"] + 1
            msg = u.get("message") or {}
            text = msg.get("text")
            if not text:
                continue
            try:
                answer = reply(text, api)
            except Exception as e:                     # one bad message must not kill the bot
                out(f"error handling a message: {type(e).__name__}: {e}")
                answer = "Sorry, something went wrong. / माफ़ कीजिए, कुछ गड़बड़ हुई।"
            try:
                tg.call("sendMessage", chat_id=msg["chat"]["id"], text=answer)
            except RuntimeError as e:
                out(str(e))


TOKEN_SHAPE = re.compile(r"\d{6,12}:[A-Za-z0-9_-]{35}")


def token_problem(token: str) -> str | None:
    """Plain-language reason a token cannot be right, without ever printing it."""
    if token != token.strip() or any(c in token for c in " \t\"'"):
        return "it contains spaces or quote marks; in .env write TELEGRAM_BOT_TOKEN=<token> with nothing around it"
    if token.lower().startswith("bot"):
        return "it starts with 'bot'; use only the part BotFather gave you (digits, a colon, then letters/digits)"
    if not TOKEN_SHAPE.fullmatch(token):
        return (f"it does not look like a Telegram token (length {len(token)}; expected digits, a colon, then "
                "35 characters). A character was probably lost while copying")
    return None


def load_token(out=print) -> str:
    """Token from the .env in the folder you run from; that file beats any stale OS environment value."""
    from dotenv import dotenv_values, find_dotenv, load_dotenv
    path = find_dotenv(usecwd=True)
    os_value = os.environ.get("TELEGRAM_BOT_TOKEN")
    file_value = (dotenv_values(path).get("TELEGRAM_BOT_TOKEN") if path else None)
    load_dotenv(path or None, override=True)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    where = f".env at {path}" if file_value else ("environment variable (no value in .env)" if token else "nowhere")
    out(f"token source: {where}; length {len(token)}")
    if os_value and file_value and os_value != file_value:
        out("note: a TELEGRAM_BOT_TOKEN environment variable with a different value exists; using the .env one.")
    return token


def main(argv=None) -> int:
    raw = load_token()
    token = raw.strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN is not set. Create a bot with @BotFather on Telegram, then put\n"
              "TELEGRAM_BOT_TOKEN=<token> in the .env file in this folder.")
        return 1
    problem = token_problem(raw)
    if problem:
        print(f"TELEGRAM_BOT_TOKEN looks wrong: {problem}.")
        return 1
    try:
        run(token)
    except KeyboardInterrupt:
        print("stopped")
    except RuntimeError as e:
        print(e)
        if "Unauthorized" in str(e):
            print("Telegram does not accept this token. In BotFather send /mybots, pick your bot, "
                  "API Token; copy it again (or use Revoke current token to get a fresh one) and update .env.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
