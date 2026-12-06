"""Yazı stili → Türkçe karakter destekli font eşleme. Hazır fontlar OFL lisanslıdır."""
from functools import lru_cache
from pathlib import Path
from PIL import ImageFont
from . import settings as S

# stil adı: (dosya, değişken-font ağırlığı)
BUILTIN = {
    "comic":       ("ComicRelief-Bold.ttf", None),      # standart kalın çizgi roman yazısı
    "comic_light": ("ComicRelief-Regular.ttf", None),   # ince/normal
    "shout":       ("Bangers-Regular.ttf", None),       # bağırma / vurgu
    "rounded":     ("Nunito.ttf", 800),                 # yumuşak, yuvarlak
    "serif":       ("Lora.ttf", 600),                   # anlatım kutuları
    "handwriting": ("PatrickHand-Regular.ttf", None),   # el yazısı
    "condensed":   ("Anton-Regular.ttf", None),         # dar, uzun başlık yazısı
}
STYLE_LABELS = {
    "comic": "Çizgi roman (kalın)", "comic_light": "Çizgi roman (ince)", "shout": "Bağırma",
    "rounded": "Yuvarlak", "serif": "Serif / anlatım", "handwriting": "El yazısı", "condensed": "Dar başlık",
}
TR_CHARS = "ğüşıöçĞÜŞİÖÇ"


def _find(fname):
    for d in (S.USER_FONT_DIR, S.BUILTIN_FONT_DIR):
        p = Path(d) / fname
        if p.exists():
            return p
    p = Path(fname)
    return p if p.exists() else None


@lru_cache(maxsize=64)
def has_turkish(path):
    try:
        from fontTools.ttLib import TTFont
        cmap = TTFont(str(path), lazy=True).getBestCmap()
        return all(ord(c) in cmap for c in TR_CHARS)
    except Exception:
        return True


@lru_cache(maxsize=64)
def _cmap(path):
    try:
        from fontTools.ttLib import TTFont
        return frozenset(TTFont(str(path), lazy=True).getBestCmap())
    except Exception:
        return None


_SUBST = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-", "\u30fc": "-",
          "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00a0": " "}


def clean_text(text, path):
    """Fontta olmayan karakterler kutu (▯) olarak çizilmesin: benzeriyle değiştir, yoksa at."""
    import unicodedata
    cm = _cmap(path)
    if not cm:
        return text
    text = unicodedata.normalize("NFC", text).replace("i\u0307", "i")
    out = []
    for c in text:
        if c.isspace() or ord(c) in cm:
            out.append(c)
            continue
        alt = _SUBST.get(c) or unicodedata.normalize("NFKC", c)
        if alt and all(ord(a) in cm for a in alt):
            out.append(alt)
    return "".join(out)


def choices():
    """Ayarlarda seçilebilecek font dosyaları (hazır + kullanıcı)."""
    names = set()
    for d in (S.BUILTIN_FONT_DIR, S.USER_FONT_DIR):
        if Path(d).exists():
            names |= {p.name for p in Path(d).iterdir() if p.suffix.lower() in (".ttf", ".otf")}
    return sorted(names)


def resolve(style, font_map=None):
    """Stil adı → (font yolu, ağırlık). Seçilen font Türkçe harfleri içermiyorsa hazır fonta döner."""
    style = style if style in BUILTIN else "comic"
    want = (font_map or {}).get(style)
    if want:
        p = _find(want)
        if p and has_turkish(str(p)):
            return str(p), None
    fname, weight = BUILTIN[style]
    p = _find(fname) or _find(BUILTIN["comic"][0])
    return str(p), weight


@lru_cache(maxsize=256)
def load(path, size, weight=None):
    f = ImageFont.truetype(path, int(size))
    if weight:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f
