"""Ayarlar, uygulama klasörleri ve API anahtarı saklama."""
import json, os, sys
from pathlib import Path

APP_DIR = Path(os.environ.get("APPDATA") or (Path.home() / ".config")) / "MangaTranslator"
PROJECTS_DIR = APP_DIR / "projects"
USER_FONT_DIR = APP_DIR / "fonts"
SETTINGS_FILE = APP_DIR / "settings.json"
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
BUILTIN_FONT_DIR = BASE_DIR / "fonts"

DEFAULTS = {
    "provider": "antigravity", # çeviri sağlayıcısı: "antigravity" (yerel agy CLI) | "gemini" (REST API)
    "agy_path": "",            # boş = otomatik bul (%LOCALAPPDATA%\agy\bin\agy.exe veya PATH)
    "model": "gemini-4-hydrogen",  # Gemini 4 Hydrogen
    "rpm": 10,                 # dakikada en fazla istek
    "render_long_side": 2200,  # PDF sayfası render boyutu (uzun kenar px)
    "jpeg_quality": 90,
    "translate_sfx": False,    # efekt yazıları (SFX) çevrilsin mi
    "auto_export": True,       # bölüm bitince PDF üret
    "export_cbz": False,       # PDF'e ek olarak .cbz de üret
    "eco_batch": 0,            # istek başına en fazla kutu sayısı (0 = sınırsız: bölümün tamamı tek istekte)
    "ocr_engine": "auto",      # OCR: "auto" (RapidOCR varsa o) | "rapid" | "tesseract"
    "inpaint": "opencv",       # desenli zeminde yazı silme: "opencv" (hızlı) | "manga_lama" (kaliteli, ~207 MB model)
    "remove_credits": True,    # "TRANSLATION: ... LETTERING: ..." gibi İngilizce sürüm künyelerini sil (çevirme)
    "erase_nearby": True,      # OCR'ın kaçırdığı yakın harfleri ("HE'S", "T...Y") de sil (modelsiz, hızlı)
    "text_detector_model": False,  # bunun için yazı bulucu model kullan (~95 MB; yavaş işlemcide sayfa başı dakikalar)
    "text_snap": True,         # kutuları sayfadaki gerçek yazıya hizala (silme alanı yazıya oturur)
    "tesseract_path": "",
    "rtl": True,               # okuma sırası sağdan sola (manga)
    "font_map": {},            # {stil: font dosyası}
    "proofread": False,        # çeviriden sonra ikinci bir istekle hataları kontrol ettir (paket başına +1 istek)
    "visual_qa": False,        # çeviri sonrası Antigravity görsel denetim (orijinal vs çevrilmiş sayfa karşılaştırma + düzeltme)
    "visual_qa_rounds": 1,     # görsel denetim en fazla tur sayısı (1 veya 2)
    "auto_fallback": False,    # model art arda "yoğun" (503) derse otomatik olarak yedek modele geç
}


def ensure_dirs():
    for d in (APP_DIR, PROJECTS_DIR, USER_FONT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load():
    ensure_dirs()
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass
    # Bir kerelik geçiş: eski varsayılanlar (Flash-Lite takma adı / yoğun Flash) 3.5 Flash Lite'a alınır.
    # Kullanıcı sonra Ayarlar'dan başka model seçerse bu bayrak sayesinde bir daha değiştirilmez.
    if not s.get("model_upgraded_v3"):
        if s.get("model") in ("gemini-flash-lite-latest", "gemini-flash-latest"):
            s["model"] = DEFAULTS["model"]
        s["model_upgraded_v3"] = True
        s.pop("model_upgraded_v2", None)
        try:
            if SETTINGS_FILE.exists():
                save(s)
        except Exception:
            pass
    # Kullanıcı isteği: yoğunlukta başka modele geçilmesin, seçili modelde beklenerek devam edilsin.
    if not s.get("fallback_off_v1"):
        s["auto_fallback"] = False
        s["fallback_off_v1"] = True
        try:
            if SETTINGS_FILE.exists():
                save(s)
        except Exception:
            pass
    # Kullanıcı isteği: model Hydrogen, çeviri kontrolü kapalı, bölümün tamamı tek istekte (bir kerelik geçiş).
    if not s.get("single_request_v1"):
        s["model"] = DEFAULTS["model"]
        s["proofread"] = False
        s["eco_batch"] = 0
        s["single_request_v1"] = True
        try:
            if SETTINGS_FILE.exists():
                save(s)
        except Exception:
            pass
    # Bir kerelik geçiş: varsayılan çeviri sağlayıcısı Antigravity CLI olarak ayarlanır.
    if not s.get("agy_provider_v1"):
        s["provider"] = "antigravity"
        s["agy_provider_v1"] = True
        try:
            if SETTINGS_FILE.exists():
                save(s)
        except Exception:
            pass
    return s


def find_agy_bin(custom=""):
    """Sistemdeki Antigravity CLI (agy) çalıştırılabilir dosyasını bulur; yoksa boş metin döner."""
    import shutil
    if custom and str(custom).strip():
        p = Path(str(custom).strip())
        if p.is_file():
            return str(p)
    found = shutil.which("agy") or shutil.which("agy.exe")
    if found:
        return found
    candidates = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "agy" / "bin" / "agy.exe")
        candidates.append(Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe")
    else:
        candidates.append(Path.home() / ".local" / "bin" / "agy")
    for c in candidates:
        if c.is_file():
            return str(c)
    return ""


def save(s):
    ensure_dirs()
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, SETTINGS_FILE)


def get_api_key_info():
    """-> (anahtar, kaynak). Öncelik: Ayarlar'da kaydedilen (Kimlik Bilgileri Yöneticisi / dosya), sonra ortam değişkeni."""
    try:
        import keyring
        k = keyring.get_password("MangaTranslator", "gemini")
        if k:
            return k, "Windows Kimlik Bilgileri Yöneticisi"
    except Exception:
        pass
    try:
        k = json.loads((APP_DIR / "key.json").read_text()).get("key", "")
        if k:
            return k, "yerel dosya (key.json)"
    except Exception:
        pass
    k = os.environ.get("GEMINI_API_KEY", "")
    return (k, "ortam değişkeni GEMINI_API_KEY") if k else ("", "yok")


def get_api_key():
    return get_api_key_info()[0].strip()


def delete_api_key():
    """Kayıtlı anahtarı (Kimlik Bilgileri Yöneticisi + yerel dosya) siler. Ortam değişkenine dokunmaz."""
    try:
        import keyring
        keyring.delete_password("MangaTranslator", "gemini")
    except Exception:
        pass
    try:
        (APP_DIR / "key.json").unlink()
    except OSError:
        pass


def set_api_key(key):
    """Windows Credential Manager (keyring) varsa orada, yoksa yerel dosyada saklar."""
    try:
        import keyring
        keyring.set_password("MangaTranslator", "gemini", key)
        try:
            (APP_DIR / "key.json").unlink()
        except OSError:
            pass
        return "keyring"
    except Exception:
        ensure_dirs()
        (APP_DIR / "key.json").write_text(json.dumps({"key": key}))
        return "dosya"
