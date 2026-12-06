"""Çeviri istemcileri: Gemini REST API ve yerel Antigravity CLI (yalnızca metin gönderilir)."""
import json, os, random, re, subprocess, threading, time
import requests

API = "https://generativelanguage.googleapis.com/v1beta"


class GeminiError(Exception):
    def __init__(self, msg, permanent=False, raw=""):
        super().__init__(msg)
        self.permanent = permanent
        self.raw = raw          # okunamayan yanıt metni (yarım kalan JSON'dan kurtarma için)


class Stopped(Exception):
    pass


class GeminiBusy(GeminiError):
    """Google sunucuları art arda "yoğun" (5xx) dedi: kuyruk temiz biçimde durur, ilerleme korunur.
    Başarısız istekler de günlük kotadan düştüğü için sonsuza kadar denenmez."""
    def __init__(self, msg, raw=""):
        super().__init__(msg, permanent=True, raw=raw)


BUSY_WAITS = (30, 60, 120)   # 503'te en çok 3 yeniden deneme: 30 sn, 60 sn, 120 sn bekleyerek


class GeminiTimeout(GeminiError):
    """Yanıt süre sınırında gelmedi (genelde paket çok büyük ya da sunucu yoğun). Paket bölünmez; o bölüm sonraki çalıştırmada yeniden denenir."""


STYLE_GUIDES = {
    "natural": (
        "Translation style: Natural & idiomatic Turkish. Adapt slang, idioms, jokes, and emotional nuances "
        "into fluent everyday Turkish as people actually speak, matching each character's personality and social distance (sen/siz)."
    ),
    "detailed": (
        "Translation style: Detailed & faithful Turkish. Preserve every nuance, subtext, cultural reference, "
        "honorific/form of address, and descriptive detail from the original English without oversimplifying or omitting meaning."
    ),
    "dramatic": (
        "Translation style: Expressive & dramatic Turkish. Use impactful, vivid, and atmospheric Turkish suited for "
        "action, fantasy, historical, or intense emotional scenes while keeping dialogue punchy."
    ),
}


TEXT_PROMPT = """You are a professional manga localizer (English -> Turkish).
Below is JSON: a list of speech bubbles / captions extracted by OCR from consecutive manga pages, in reading order.
Each id is "<page>_<n>": items with the same page number are on the same page, so read the whole page as one scene.
Return ONLY JSON: {{"summary": "<one short English sentence on the story so far>",
 "new_terms": [{{"en": "..", "tr": ".."}}],
 "items": [{{"id": "<same id>", "tr": "<Turkish translation>"}}]}}
Rules:
- Keep every id. The OCR text may contain mistakes (wrong letters, split/broken words, glued words like "ASYOU", punctuation glitches): reconstruct the intended English text from context before translating.
- One item may hold two short sentences from two bubbles drawn next to each other; translate ALL of them, in order.
- Translate into natural, fluent Turkish matching each character's personality, register (sen/siz), and emotional tone across the scene. Keep it concise so it fits in a bubble.
- MEANING FIRST. Work out from the neighbouring lines who is speaking to whom, and keep the grammatical person exactly as in the English: "you" stays 2nd person, "I" stays 1st person, "she/he" stays 3rd person (e.g. "Have you always been this short?" -> "Hep bu kadar kısa mıydın?", never "mıydım"). Do not add meaning that is not there (no extra "de/da", "bile", "yine" unless the English says it) and do not drop any clause: every part of the English sentence must appear in the Turkish.
- Use only real, everyday Turkish words. Never invent words, never Turkify English words or idioms literally (e.g. "in forever" -> "yıllardır"/"çoktandır", never "eonlerdir"; "Hey" -> "Hey" or "Baksanıza", never "Heysan"). Translate the idiom's meaning, not its words.
- Character and place names stay exactly as written (Daichi, Akira); only add Turkish suffixes with an apostrophe (Akira'yla, Daichi'ye).
- Write in normal Turkish sentence case (not ALL CAPS), even if the English is in capitals.
- Spelling must be correct standard Turkish: suffixes follow vowel harmony and consonant changes (donutçuya, kitabı, Akira'yla), "mi/mı/mu/mü" is written separately, "de/da" (also) is written separately, "ki" rules are respected. Informal spoken forms are fine in dialogue when natural ("di mi", "napıyorsun") but must be spelled consistently.
- A line that ends with "-" (e.g. "SH-", "IS THIS 'CAUSE I SAID-") is cut off mid-word or interrupted: keep it interrupted in Turkish too.
- Vocal cries, grunts, and screams spoken by characters in speech bubbles (e.g. "GAH!", "GYAH!", "GRAAAH!", "GRAH!", "AUGH!", "URK!", "WHOA!", "OOF!") MUST be adapted into natural Turkish vocalizations ("Aaah!", "İyaah!", "Ögh!", "Raaah!", "Öh!", "Vay!", "Uuf!") — never copy English "Gah!" or "Grah!" unchanged.
- Pure vowelless breathing / background sound-effect tokens (e.g. "HFF", "FFF", "SHHH", "ZZZ") and non-dialogue noise/watermarks/scanlator credits: return "" for their tr.
- Translator/sign notes starting with "*" (e.g. "*SIGN: HOSPITAL", "*SIGN HOSPITAL") must ALWAYS be translated into concise Turkish keeping the "*" prefix (e.g. "*Tabela: Hastane").
- Items with the same "bubble" value are parts of ONE connected (double) speech bubble: the same character speaking, read in item order. Treat them as one continuous utterance; a sentence may run on from one part into the next. Translate them together so the parts read naturally in Turkish one after another, but keep each part's content in its own item (do not move words between items).
- Items with "free": true are words drawn directly on the artwork (outside speech bubbles). Translate them if they are dialogue, thoughts, narration or a short exclamation a character says (e.g. "HE'S", "Whee!", "Sure.", "I remember him..."); a sentence may continue across neighbouring items, keep each part in its own item. Text shown on a phone or computer screen (chat messages, notifications, search history, e.g. "Meet you at the gate.", "exhibit at Hakata Station"), notes, letters and captions must ALWAYS be translated too, even when the OCR glued words together or cut a word off; never return "" for them. Only if an item is a pure sound effect / onomatopoeia (e.g. BAM, THUD, SQUIRM, FWOOSH, BUSTLE) return "" for it.
- Use correct Turkish characters (ç ğ ı İ ö ş ü). No explanations.
- Before answering, re-read every Turkish line next to its English: fix wrong person/subject, missing or added meaning, invented words and spelling mistakes.{style}{glossary}{context}
INPUT:
{payload}"""


PROOF_PROMPT = """You are a senior Turkish manga editor. Below is JSON: English manga lines (OCR, may contain small OCR glitches)
and their draft Turkish translations, in reading order. Ids are "<page>_<n>"; same page number = same scene.
Check every draft against its English and fix ONLY real errors:
- wrong meaning, or wrong grammatical person/subject (e.g. "Have you always been this short?" must be "...mıydın?", not "...mıydım?"),
- a part of the English left untranslated, or meaning added that is not in the English,
- invented / non-existent words, English words Turkified literally ("eonlerdir", "Heysan"), untranslated English,
- spelling, vowel-harmony and suffix mistakes ("donutçıya" -> "donutçuya"), mi/de/ki written wrongly, wrong Turkish characters.
Do NOT rewrite lines that are already correct, do not change style or tone, keep names and glossary terms as they are,
keep the length similar so it still fits the bubble, keep interrupted lines (ending with "-") interrupted, and never turn an empty draft into text.
Return ONLY JSON: {{"fixes": [{{"id": "<id>", "tr": "<corrected Turkish>"}}]}} with only the lines you changed (empty list if all are fine).{style}{glossary}{context}
INPUT:
{payload}"""


def _parse_json(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _is_complete_payload(text):
    """Akıştan gelen metnin dıştaki {...} nesnesi kapanmış geçerli bir çeviri/kontrol JSON'u olup olmadığını sınar."""
    if not text or "}" not in text:
        return False
    try:
        obj = _parse_json(text)
    except Exception:
        return False
    return isinstance(obj, dict) and ("items" in obj or "fixes" in obj)


def _kill_proc(proc):
    """Alt süreci ve açık boru uçlarını bekletmeden kapatır (Windows conhost miras kilitlenmelerini önler)."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _salvage_items(text):
    """Bozuk/yarım JSON yanıtındaki tam {"id": ..., "tr": ...} nesnelerini çıkarır."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            o = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(o, dict) and "id" in o and "tr" in o:
            out.append(o)
    return out


def _retry_wait(r, attempt):
    """Bekleme: Retry-After (saniye) > yanıt gövdesindeki retryDelay ("37s") > üstel geri çekilme."""
    h = (r.headers.get("Retry-After") or "").strip()
    if h:
        try:
            return min(300.0, max(1.0, float(h)))
        except ValueError:
            pass
    try:
        for d in r.json().get("error", {}).get("details", []) or []:
            m = re.match(r"^\s*(\d+(?:\.\d+)?)s\s*$", str(d.get("retryDelay", "")))
            if m:
                return min(300.0, max(1.0, float(m.group(1)) + 1))
    except Exception:
        pass
    return min(90, 4 * 2 ** attempt + random.random() * 3)


def _bool(v, default=False):
    """Model bazen "false" gibi metin döndürür; bool("false") True olmasın."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "evet"):
            return True
        if s in ("false", "0", "no", "hayır", "hayir", ""):
            return False
        return default
    return default if v is None else bool(v)


# Seçili model art arda "yoğun" (503) derse sırayla denenen yedekler (testte 3.5 Lite en isabetli ve en az yoğun çıktı).
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash",
    "gemini-2.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite",
]


class Gemini:
    provider_label = "Gemini"

    def __init__(self, api_key, model, rpm=10, stop=None, log=None, img_side=2000,
                 thinking_level="medium", translation_style="natural", custom_prompt="", auto_fallback=True):
        self.key, self.model, self.img_side = api_key, model, int(img_side)
        self.base_model = model
        self.auto_fallback = bool(auto_fallback)
        self._avail, self._tried = None, set()
        self.thinking_level = str(thinking_level or "medium").strip().lower()
        self.translation_style = str(translation_style or "natural").strip().lower()
        self.custom_prompt = str(custom_prompt or "").strip()
        self.min_gap = 60.0 / max(1, rpm)
        self.stop = stop or threading.Event()
        self.log = log or (lambda m: None)
        self._last = 0.0
        self.read_timeout = 900   # bölümün tamamı tek istekte gittiği için uzun bekleme süresi (15 dk)

    def _thinking_config(self):
        lvl = self.thinking_level
        if lvl in ("", "auto", "default"):
            return None
        m = (self.model or "").lower()
        # "gemini-flash-lite-latest" gibi takma adlar da Gemini 3+ modellerine gider (ör. gemini-3.5-flash-lite);
        # ayar gönderilmezse model kendi varsayılanıyla çalışır ve yoğun saatlerde 503 alır. Desteklenmezse
        # _post() 400 alınca ayarı çıkarıp yeniden dener.
        if not (re.search(r"gemini-(?:3|4)", m) or m.endswith("-latest")):
            return None
        if lvl == "minimal" and "gemini-4" in m:
            lvl = "low"
        if lvl == "xhigh" and "gemini-4-hydrogen" not in m:
            lvl = "high"
        if lvl in ("minimal", "low", "medium", "high", "xhigh"):
            return {"thinkingLevel": lvl}
        return None

    def _gen_config(self):
        gc = {"responseMimeType": "application/json"}
        tc = self._thinking_config()
        if tc:
            gc["thinkingConfig"] = tc
        return gc

    def _extra_instructions(self):
        parts = []
        guide = STYLE_GUIDES.get(self.translation_style, STYLE_GUIDES["natural"])
        if guide:
            parts.append(f"- {guide}")
        if self.custom_prompt:
            parts.append(f"- Additional user translation instructions (follow strictly):\n  {self.custom_prompt}")
        return ("\n" + "\n".join(parts)) if parts else ""

    def _sleep(self, secs):
        end = time.time() + secs
        while time.time() < end:
            if self.stop.is_set():
                raise Stopped()
            time.sleep(min(0.25, max(0, end - time.time())))

    def _request(self, url, payload):
        """İsteği ayrı iş parçacığında gönderir; Durdur'a basılınca yanıtı beklemeden hemen çıkar
        (yarıda kalan istek arka planda kendi kendine biter, sonucu kullanılmaz)."""
        box = {}

        def go():
            try:
                box["r"] = requests.post(url, json=payload, timeout=(20, self.read_timeout),
                                         headers={"x-goog-api-key": self.key, "Content-Type": "application/json"})
            except Exception as e:
                box["e"] = e
        t = threading.Thread(target=go, daemon=True)
        t.start()
        t0 = time.time()
        next_note = 30
        while t.is_alive():
            if self.stop.is_set():
                raise Stopped()
            t.join(0.2)
            waited = time.time() - t0
            if waited >= next_note:
                self.log(f"    Gemini yanıtı bekleniyor... ({int(waited)} sn; bölümün tamamı tek istekte, birkaç dk sürebilir)")
                next_note += 30
        if "e" in box:
            raise box["e"]
        return box["r"]

    def _fallbacks(self):
        """Seçili model yoğunken sırayla denenecek yedek modeller (hesapta bulunanlar)."""
        if self._avail is None:
            try:
                self._avail = set(self.list_models())
            except Exception:
                self._avail = set()
        chain = [m for m in FALLBACK_MODELS if m != self.base_model]
        return [m for m in chain if not self._avail or m in self._avail]

    def _switch_model(self, why):
        """Sıradaki yedek modele geçer; kalmadıysa False. Geçiş bu çalıştırma boyunca geçerli kalır."""
        if not self.auto_fallback:
            return False
        self._tried.add(self.model)
        nxt = next((m for m in [self.base_model] + self._fallbacks() if m not in self._tried), None)
        if not nxt:
            return False
        self.log(f"  ! {self.model} {why}; {nxt} modeline geçiliyor...")
        self.model = nxt
        return True

    def _post(self, payload):
        if not self.key:
            raise GeminiError("API anahtarı girilmemiş (Ayarlar).", permanent=True)
        timeouts, busy, rounds = 0, 0, 0
        self._tried = set()
        payload["generationConfig"] = self._gen_config()
        for attempt in range(24):          # kısa beklemelerle birkaç dakika boyunca denenir
            url = f"{API}/models/{self.model}:generateContent"
            self._sleep(max(0.0, self._last + self.min_gap - time.time()))
            self._last = time.time()
            try:
                r = self._request(url, payload)
            except requests.Timeout:
                timeouts += 1
                if self._switch_model(f"{self.read_timeout} sn içinde yanıt vermedi"):
                    payload["generationConfig"] = self._gen_config()
                    continue
                if timeouts >= 2:
                    raise GeminiTimeout(f"Gemini {self.read_timeout} sn içinde yanıt vermedi.")
                self.log(f"Gemini {self.read_timeout} sn içinde yanıt vermedi, bir kez daha deneniyor...")
                continue
            except requests.RequestException as e:
                wait = min(60, 2 ** min(attempt, 6) + random.random())
                self.log(f"Ağ hatası ({e.__class__.__name__}), {wait:.0f} sn sonra tekrar...")
                self._sleep(wait)
                continue
            if r.status_code == 200:
                return r.json()
            msg = ""
            try:
                msg = r.json().get("error", {}).get("message", "")
            except Exception:
                msg = r.text[:200]
            if r.status_code == 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                payload["generationConfig"].pop("thinkingConfig", None)
                continue
            if r.status_code == 404 and self._switch_model("bulunamadı (404)"):
                payload["generationConfig"] = self._gen_config()
                continue
            if r.status_code in (400, 401, 403, 404):
                raise GeminiError(f"API hatası {r.status_code}: {msg}", permanent=True)
            if r.status_code == 429 and (self.model != self.base_model or re.search(r"per ?day|daily", msg, re.I)):
                # Günlük kota bitti ya da yedek modelin bu hesapta kotası yok: sıradaki modele geçilir.
                if self._switch_model("kota sınırında (429)"):
                    payload["generationConfig"] = self._gen_config()
                    continue
            if r.status_code == 429 and re.search(r"per ?day|daily", msg, re.I):
                raise GeminiError("Günlük ücretsiz kota doldu. Kota Pasifik saatiyle gece yarısı sıfırlanır "
                                  "(Türkiye'de yaklaşık 10:00-11:00). Kalan sayfalar yarın kaldığı yerden devam eder; "
                                  "ya da Ayarlar'dan daha yüksek günlük kotalı (ör. 3.5 Flash Lite) bir model seçin.", permanent=True)
            if r.status_code in (500, 502, 503, 504):
                busy += 1
                # Aynı model art arda 2 kez "yoğun" derse (yedek model açıksa) sıradaki yedek modele geçilir.
                if busy >= 2 and self._switch_model(f"yoğun (API {r.status_code})"):
                    busy = 0
                    payload["generationConfig"] = self._gen_config()
                    continue
                # "Yoğun" yanıtı alan istekler de günlük kotadan (ör. 20 istek) düşer: kısa aralıklarla 20 kez
                # denemek kotayı bitiriyordu. En çok 3 kez, giderek uzayan beklemelerle denenir; olmazsa durulur.
                if busy > len(BUSY_WAITS):
                    raise GeminiBusy(
                        f"Google sunucuları şu an çok yoğun (API {r.status_code}, {busy} deneme). Kotayı boşa harcamamak "
                        "için durduruldu. Biraz sonra (15-30 dk) yeniden çalıştırın; kaldığı yerden devam eder.")
                wait = max(float(BUSY_WAITS[busy - 1]), min(300.0, _retry_wait(r, 0) if r.headers.get("Retry-After") else 0.0))
                wait += random.random() * 3
                self.log(f"API {r.status_code} (Google sunucusu yoğun), {wait:.0f} sn sonra tekrar deneniyor "
                         f"({busy}/{len(BUSY_WAITS)})...")
                self._sleep(wait)
                continue
            if r.status_code == 429:
                wait = _retry_wait(r, attempt)
                self.log(f"API 429 (hız sınırı), {wait:.0f} sn bekleniyor...")
                self._sleep(wait)
                continue
            raise GeminiError(f"API hatası {r.status_code}: {msg}")
        raise GeminiError("API çok kez başarısız oldu (yeniden deneme bitti). Google sunucuları şu an çok yoğun; "
                          "biraz sonra yeniden deneyin.")

    def list_models(self):
        r = requests.get(f"{API}/models?pageSize=100", headers={"x-goog-api-key": self.key}, timeout=30)
        if r.status_code != 200:
            raise GeminiError(f"Model listesi alınamadı ({r.status_code}).", permanent=True)
        return sorted(m["name"].split("/")[-1] for m in r.json().get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))

    def _ask_json(self, prompt):
        """İsteği gönderir ve yanıttaki JSON'u döndürür (okunamazsa bir kez daha dener)."""
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": self._gen_config()}
        last = None
        for _ in range(2):
            data = self._post(body)
            text = ""
            try:
                text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
                return _parse_json(text)
            except (KeyError, IndexError, ValueError, TypeError) as e:
                last = GeminiError(f"Yanıt okunamadı ({e}).", raw=text)
        raise last

    @staticmethod
    def _glossary_text(glossary):
        if not glossary:
            return ""
        return "\n- Glossary (use EXACTLY these Turkish forms):\n" + "\n".join(f"  {a} = {b}" for a, b in list(glossary)[:250])

    @staticmethod
    def _context_text(context):
        if not context:
            return ""
        return "\n- Story so far:\n" + "\n".join(f"  * {c}" for c in context)

    def proofread(self, items, glossary=(), context=()):
        """items: [(id, ingilizce, türkçe)] -> {id: düzeltilmiş türkçe}. Yalnızca hatalı bulunan satırlar döner."""
        items = [(i, en, tr) for i, en, tr in items if tr]
        if not items:
            return {}
        payload = json.dumps([dict(id=i, en=en, tr=tr) for i, en, tr in items], ensure_ascii=False)
        d = self._ask_json(PROOF_PROMPT.format(style=self._extra_instructions(), glossary=self._glossary_text(glossary),
                                               context=self._context_text(context), payload=payload))
        valid = {i for i, _, _ in items}
        out = {}
        for f in (d.get("fixes", []) if isinstance(d, dict) else []) or []:
            if isinstance(f, dict) and str(f.get("id")) in valid and str(f.get("tr", "")).strip():
                out[str(f["id"])] = str(f["tr"]).strip()
        return out

    def translate_texts(self, items, glossary=(), context=(), free_ids=(), bubbles=None):
        """items: [(id, text)] -> (dict id->tr, new_terms, summary). Yalnızca metin gönderilir (çok az token)."""
        gl = self._glossary_text(glossary)
        cx = self._context_text(context)
        st = self._extra_instructions()
        free_ids = set(free_ids or ())
        bubbles = bubbles or {}
        payload = json.dumps([dict(id=i, text=t, **({"free": True} if i in free_ids else {}),
                                   **({"bubble": bubbles[i]} if i in bubbles else {})) for i, t in items],
                             ensure_ascii=False)
        try:
            d = self._ask_json(TEXT_PROMPT.format(style=st, glossary=gl, context=cx, payload=payload))
        except GeminiError as e:
            # Yanıt yarıda kesildi ya da bozuk geldi: içindeki tam {"id": ..., "tr": ...} satırları kurtarılır.
            # Eksik kalanları çağıran taraf ayrıca yeniden ister.
            got = _salvage_items(e.raw) if not e.permanent else []
            if not got:
                raise
            self.log(f"  ! Yanıt bozuk geldi; {len(got)}/{len(items)} metin kurtarıldı, kalanlar yeniden istenecek.")
            d = {"items": got}
        try:
            out = {str(i["id"]): str(i.get("tr", "")).strip() for i in d.get("items", []) if isinstance(i, dict) and "id" in i}
            terms = [(str(t.get("en", "")), str(t.get("tr", ""))) for t in d.get("new_terms", []) or []
                     if isinstance(t, dict) and t.get("en") and t.get("tr")]
            return out, terms, str(d.get("summary", ""))
        except (AttributeError, KeyError, ValueError, TypeError) as e:
            raise GeminiError(f"Yanıt okunamadı ({e}).")


AGY_DIRECT_PREFIX = (
    "IMPORTANT: Do NOT call or invoke any tools, shell commands, file operations, or subagents. "
    "Respond directly in a single turn with ONLY the raw JSON object requested below (no markdown prose or explanations).\n\n"
)

LEGACY_GEMINI_TO_AGY = {
    "gemini-flash-lite-latest": "gemini-3.8-flash",
    "gemini-flash-latest": "gemini-3.8-flash",
    "gemini-3.5-flash-lite": "gemini-3.8-flash",
    "gemini-3.5-flash": "gemini-3.8-flash",
    "gemini-2.5-flash": "gemini-3.8-flash",
    "gemini-2.5-flash-lite": "gemini-3.8-flash",
}


class AntigravityCLI(Gemini):
    """Yerel Antigravity CLI (agy --input-format stream-json) üzerinden API anahtarsız çeviri istemcisi."""

    provider_label = "Antigravity"

    def __init__(self, model, rpm=60, stop=None, log=None, thinking_level="medium",
                 translation_style="natural", custom_prompt="", agy_path=""):
        super().__init__("", model, rpm=rpm, stop=stop, log=log, thinking_level=thinking_level,
                         translation_style=translation_style, custom_prompt=custom_prompt, auto_fallback=False)
        self.agy_path = str(agy_path or "").strip()
        # Antigravity CLI yerel oturum kullandığından varsayılan bekleme aralığını gereksiz uzatmayız (rpm yüksekse anında geçer)
        self.min_gap = 0.0 if rpm >= 30 else 60.0 / max(1, rpm)

    def _bin(self):
        from . import settings as S
        b = S.find_agy_bin(self.agy_path)
        if not b:
            raise GeminiError(
                "Antigravity CLI (agy) bulunamadı. Antigravity kurulu olduğundan emin olun "
                "ya da Ayarlar'dan çeviri sağlayıcısını Gemini REST API yapın.",
                permanent=True,
            )
        return b

    def _work_dir(self):
        from . import settings as S
        d = S.APP_DIR / "agy_workspace"
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    def _resolve_model_and_efforts(self):
        raw = (self.model or "gemini-4-hydrogen").strip()
        raw = LEGACY_GEMINI_TO_AGY.get(raw.lower(), raw)
        m = re.match(r"^(.+)-(low|medium|high|xhigh|max)$", raw, flags=re.I)
        if m:
            base, slug_eff = m.group(1), m.group(2).lower()
        else:
            base, slug_eff = raw, None
        lvl = (self.thinking_level or "").strip().lower()
        if lvl == "minimal":
            lvl = "low"
        if lvl in ("low", "medium", "high", "xhigh", "max"):
            efforts = [lvl]
            if lvl == "xhigh":
                efforts.append("high")
            if lvl != "medium":
                efforts.append("medium")
            efforts.append(None)
        elif slug_eff:
            efforts = [slug_eff, None]
        else:
            efforts = [None]
        # Sırayı koruyarak tekrarları kaldır
        uniq = []
        for e in efforts:
            if e not in uniq:
                uniq.append(e)
        return base, uniq

    def _run_once(self, prompt, model_name, effort):
        agy = self._bin()
        cmd = [
            agy,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--disable-slash-commands",
        ]
        if model_name:
            cmd += ["--model", model_name]
        if effort:
            cmd += ["--effort", effort]

        env = os.environ.copy()
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=self._work_dir(),
                env=env,
                creationflags=flags,
            )
        except OSError as e:
            raise GeminiError(f"Antigravity CLI başlatılamadı: {e}", permanent=True)

        now0 = time.time()
        box = {
            "chunks": [],
            "result": None,
            "chars": 0,
            "err": None,
            "stderr": "",
            "stderr_lines": [],
            "last_ts": now0,
            "resp_done_ts": None,
        }

        def stderr_reader():
            try:
                for el in iter(proc.stderr.readline, ""):
                    if not el:
                        break
                    box["stderr_lines"].append(el)
                    if len(box["stderr_lines"]) > 200:
                        box["stderr_lines"] = box["stderr_lines"][-200:]
            except Exception:
                pass

        def reader():
            try:
                msg = json.dumps({"event": "user", "message": {"content": AGY_DIRECT_PREFIX + prompt}}, ensure_ascii=False) + "\n"
                proc.stdin.write(msg)
                proc.stdin.flush()
                proc.stdin.close()
            except Exception as e:
                box["err"] = e
                return
            try:
                for line in iter(proc.stdout.readline, ""):
                    s = line.strip()
                    if not s:
                        continue
                    box["last_ts"] = time.time()
                    try:
                        ev = json.loads(s)
                    except Exception:
                        continue
                    kind = ev.get("event")
                    if kind == "step_update":
                        su = ev.get("step_update") or {}
                        stype = su.get("step_type")
                        state = su.get("state")
                        delta = su.get("text_delta") or ""
                        if stype == "agent_response":
                            if delta:
                                box["chunks"].append(delta)
                                box["chars"] += len(delta)
                            if state == "DONE" and box["chars"] > 0:
                                box["resp_done_ts"] = time.time()
                            elif state == "ACTIVE":
                                box["resp_done_ts"] = None
                    elif kind == "result":
                        box["result"] = ev.get("result") or {}
                        break
            except Exception as e:
                box["err"] = e

        te = threading.Thread(target=stderr_reader, daemon=True)
        te.start()
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t0 = time.time()
        next_note = 30
        stall_limit = min(self.read_timeout, 180)
        try:
            while t.is_alive():
                if self.stop.is_set():
                    _kill_proc(proc)
                    raise Stopped()
                t.join(0.2)
                if box["result"] is not None:
                    break
                now = time.time()
                waited = now - t0
                idle = now - box["last_ts"]
                # Yanıt adımı tamamlandıysa veya JSON nesnesi eksiksiz kapanıp akış sessizleştiyse bekletmeden bitir
                if box["resp_done_ts"] is not None and (now - box["resp_done_ts"]) >= 2.5:
                    full_txt = "".join(box["chunks"])
                    if _is_complete_payload(full_txt):
                        box["result"] = {"status": "SUCCESS", "response": full_txt}
                        break
                if box["chars"] > 10 and idle >= 8.0:
                    full_txt = "".join(box["chunks"])
                    if _is_complete_payload(full_txt):
                        box["result"] = {"status": "SUCCESS", "response": full_txt}
                        break
                if waited >= self.read_timeout or idle >= stall_limit:
                    _kill_proc(proc)
                    full_txt = "".join(box["chunks"])
                    if _is_complete_payload(full_txt):
                        box["result"] = {"status": "SUCCESS", "response": full_txt}
                        break
                    raise GeminiTimeout(f"Antigravity {int(waited)} sn içinde yanıtı tamamlayamadı.")
                if waited >= next_note:
                    prog_txt = f", {box['chars']} karakter alındı" if box["chars"] else ""
                    self.log(f"    Antigravity yanıtı bekleniyor... ({int(waited)} sn{prog_txt})")
                    next_note += 30
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
        finally:
            _kill_proc(proc)
            box["stderr"] = "".join(box["stderr_lines"]).strip()

        return proc.returncode, box

    def _ask_json(self, prompt):
        base_model, efforts = self._resolve_model_and_efforts()
        last_err = None
        eff_idx = 0

        for attempt in range(4):
            self._sleep(max(0.0, self._last + self.min_gap - time.time()))
            self._last = time.time()
            effort = efforts[min(eff_idx, len(efforts) - 1)]
            rc, box = self._run_once(prompt, base_model, effort)

            res = box.get("result") or {}
            joined = "".join(box["chunks"])
            status = res.get("status") or ("SUCCESS" if (rc == 0 or _is_complete_payload(joined)) and joined else "ERROR")
            err_msg = (res.get("error") or box.get("stderr") or "").strip()
            text = res.get("response") if isinstance(res.get("response"), str) and res.get("response") else joined

            if status == "SUCCESS" and text.strip():
                try:
                    return _parse_json(text)
                except Exception as e:
                    last_err = GeminiError(f"Antigravity yanıtı JSON olarak okunamadı ({e}).", raw=text)
                    self.log("  ! Antigravity yanıtı JSON biçiminde değildi, yeniden deneniyor...")
                    continue

            low_err = err_msg.lower()
            if "invalid model selection" in low_err or ("effort" in low_err and "not" in low_err):
                if eff_idx + 1 < len(efforts):
                    nxt_eff = efforts[eff_idx + 1]
                    self.log(f"  · {base_model} için '{effort}' düşünme seviyesi desteklenmiyor; "
                             f"{nxt_eff or 'varsayılan'} ile devam ediliyor...")
                    eff_idx += 1
                    continue
                raise GeminiError(f"Geçersiz Antigravity modeli ({base_model}): {err_msg[:240]}", permanent=True)

            if "authentication required" in low_err or "not authenticated" in low_err or "sign in" in low_err:
                raise GeminiError(
                    "Antigravity CLI oturumu açık değil. Terminalde 'agy' çalıştırıp hesabınızla giriş yapın.",
                    permanent=True,
                )

            if re.search(r"quota|exhausted|rate.?limit|429", low_err):
                if attempt < 2:
                    wait = 15 * (attempt + 1)
                    self.log(f"  ! Antigravity hız/kota uyarısı, {wait} sn bekleniyor...")
                    self._sleep(wait)
                    continue
                raise GeminiError(f"Antigravity kota/hız sınırı: {err_msg[:240]}", permanent=True)

            wait = 5 * (attempt + 1)
            last_err = GeminiError(f"Antigravity CLI hatası ({status}): {err_msg[:240] or 'boş yanıt'}", raw=text)
            if attempt < 2:
                self.log(f"  ! Antigravity isteği başarısız oldu ({err_msg[:120] or status}), {wait} sn sonra tekrar deneniyor...")
                self._sleep(wait)

        raise last_err or GeminiError("Antigravity CLI yanıt vermedi.")

    def list_models(self):
        agy = self._bin()
        env = os.environ.copy()
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            r = subprocess.run(
                [agy, "models"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                env=env,
                creationflags=flags,
            )
        except Exception as e:
            raise GeminiError(f"Antigravity model listesi alınamadı: {e}", permanent=True)
        if r.returncode != 0:
            raise GeminiError(f"Antigravity model listesi alınamadı: {(r.stderr or r.stdout)[:200]}", permanent=True)
        models = []
        for line in (r.stdout or "").splitlines():
            line = line.strip()
            if not line or line.lower().startswith("fetching"):
                continue
            slug = line.split("\t", 1)[0].split()[0].strip()
            base = re.sub(r"-(?:low|medium|high|xhigh|max)$", "", slug, flags=re.I)
            if base and base not in models:
                models.append(base)
        if not models:
            raise GeminiError("Antigravity CLI model döndürmedi (oturum açık mı kontrol edin).", permanent=True)
        return models


def make_client(cfg, api_key="", stop=None, log=None):
    """Ayarlardaki çeviri sağlayıcısına ('antigravity' | 'gemini') göre uygun istemciyi döndürür."""
    prov = str(cfg.get("provider", "antigravity") or "antigravity").strip().lower()
    if prov == "antigravity":
        return AntigravityCLI(
            cfg.get("model", "gemini-4-hydrogen"),
            rpm=cfg.get("rpm", 60),
            stop=stop,
            log=log,
            thinking_level=cfg.get("thinking_level", "medium"),
            translation_style=cfg.get("translation_style", "natural"),
            custom_prompt=cfg.get("custom_prompt", ""),
            agy_path=cfg.get("agy_path", ""),
        )
    return Gemini(
        api_key,
        cfg["model"],
        cfg.get("rpm", 10),
        stop,
        log,
        thinking_level=cfg.get("thinking_level", "medium"),
        translation_style=cfg.get("translation_style", "natural"),
        custom_prompt=cfg.get("custom_prompt", ""),
        auto_fallback=cfg.get("auto_fallback", False),
    )
