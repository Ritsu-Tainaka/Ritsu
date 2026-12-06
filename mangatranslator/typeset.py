"""Türkçe metni balona sığdırır ve orijinale en yakın font stiliyle çizer."""
import re
import cv2
from PIL import Image, ImageDraw
from . import fonts
from .clean import to_px, grow_box


def tr_upper(s):
    return s.replace("i", "İ").replace("ı", "I").upper()




# Çeviride sık görülen yazım karışıklıkları (ş/s): "Peş doğrusu" -> "Pes doğrusu", "peş etmek" -> "pes etmek"
_TYPOS = [
    (re.compile(r"\b([Pp])eş(\s+doğrusu)"), r"\1es\2"),
    (re.compile(r"\bPEŞ(\s+DOĞRUSU)"), r"PES\1"),
    (re.compile(r"\b([Pp])eş(\s+(?:et|ed|etti|etme|edi|edecek|eder))"), r"\1es\2"),
]


def fix_typos(text):
    for rx, rep in _TYPOS:
        text = rx.sub(rep, text)
    return text

class _Condensed:
    """Yatayda sıkıştırılmış yazı: dar balona sığmayan uzun Türkçe kelime için yazıyı küçültmek yerine
    harfler %18 daraltılır (çizgi romanlarda kullanılan "condensed" yazı gibi)."""

    def __init__(self, f, s):
        self.f, self.s = f, s
        self.size = getattr(f, "size", None)

    def getlength(self, text, *a, **k):
        return self.f.getlength(text, *a, **k) * self.s

    def __getattr__(self, name):
        return getattr(self.f, name)


_COND = [None]          # dolu iken (_load) yazı tipleri sıkıştırılmış olarak yüklenir


def _load(path, size, weight):
    f = fonts.load(path, size, weight)
    return _Condensed(f, _COND[0]) if _COND[0] else f

_VOW = set("aeıioöuüAEIİOÖUÜâîûÂÎÛ")
_APOS = {"'", "’"}


def syllables(word):
    """TDK kurallarına uygun Türkçe heceleme."""
    vs = [i for i, c in enumerate(word) if c in _VOW]
    if len(vs) < 2:
        return [word]
    cuts = []
    for a, b in zip(vs, vs[1:]):
        between = word[a + 1:b]
        special = [k for k, ch in enumerate(between) if ch in _APOS or ch == "-"]
        if special:
            cuts.append(a + 1 + special[-1] + 1)
            continue
        cons = len(between)
        cut = b if cons == 0 else b - 1
        cuts.append(cut)
    parts, prev = [], 0
    for c in cuts:
        parts.append(word[prev:c])
        prev = c
    parts.append(word[prev:])
    return [p for p in parts if p]


def _hyphenate(font, word, width, min_letters=6):
    """Satıra sığmayan kelimeyi TDK kurallarına göre hece sınırından böler."""
    if sum(c.isalpha() for c in word) < min_letters:
        return None
    sy = syllables(word)
    best = None
    for k in range(1, len(sy)):
        head, tail = "".join(sy[:k]), "".join(sy[k:])
        if sum(c.isalpha() for c in head) < 3 or sum(c.isalpha() for c in tail) < 3:
            continue
        sep = "" if head[-1] in _APOS or head.endswith("-") else "-"
        if font.getlength(head + sep) <= width:
            best = (head + sep, tail)
    return best


def _wrap(font, text, width, hyph=True):
    lines = []
    for para in text.split("\n"):
        cur = ""
        words = para.split()
        no_hyph = set()          # bir kelime en fazla bir kez bölünür (BAŞLA-DIĞI-MIZDAN olmasın)
        while words:
            word = words.pop(0)
            t = (cur + " " + word).strip()
            if font.getlength(t) <= width:
                cur = t
                continue
            if cur:
                lines.append(cur)
                cur = ""
                words.insert(0, word)
                continue
            if hyph and font.getlength(word) > width and id(word) not in no_hyph:
                hp = _hyphenate(font, word, width, min_letters=7)
                if hp:
                    lines.append(hp[0])
                    tail = hp[1]
                    words.insert(0, tail)
                    no_hyph.add(id(tail))
                    continue
            cur = word
        if cur:
            lines.append(cur)
    return lines


def _balance(font, text, width, n, hyph=True):
    """Aynı satır sayısını koruyarak en dar genişliği bulur (satırlar dengeli, elips balona uygun)."""
    base = _wrap(font, text, width, hyph)
    nh = sum(l.endswith(("-", "'", "’")) for l in base)
    lo, hi = 1, int(width)
    while lo < hi:
        mid = (lo + hi) // 2
        w = _wrap(font, text, mid, hyph)
        if (len(w) <= n and sum(l.endswith(("-", "'", "’")) for l in w) <= nh
                and max(font.getlength(l) for l in w) <= width):
            hi = mid
        else:
            lo = mid + 1
    out = _wrap(font, text, lo, hyph)
    return out if len(out) <= n and max(font.getlength(l) for l in out) <= width else base


def _break_long(font, lines, width):
    """Son çare: satır hala genişlikten büyükse önce TDK hece sınırından böler."""
    out = []
    for ln in lines:
        while font.getlength(ln) > width and len(ln) > 3:
            hp = _hyphenate(font, ln, width, min_letters=4)
            if hp:
                out.append(hp[0])
                ln = hp[1]
                continue
            i = len(ln) - 1
            while i > 1 and font.getlength(ln[:i] + "-") > width:
                i -= 1
            out.append(ln[:i] + "-")
            ln = ln[i:]
        out.append(ln)
    return out


def _best_size(text, path, weight, w, h, max_size, min_size, spacing, hyph):
    lo, hi, best = int(min_size), max(int(min_size), int(max_size)), None
    while lo <= hi:
        mid = (lo + hi) // 2
        f = _load(path, mid, weight)
        lines = _wrap(f, text, w, hyph)
        fits = max(f.getlength(l) for l in lines) <= w and len(lines) * mid * spacing <= h
        if fits:
            best, lo = (mid, lines), mid + 1
        else:
            hi = mid - 1
    return best


def fit(text, path, weight, w, h, max_size, min_size=9, spacing=1.08):
    """Önce kelime bölmeden en büyük boyut; heceden bölmek yazıyı çok belirgin büyütüyorsa (%45+) onu seçer."""
    plain = _best_size(text, path, weight, w, h, max_size, min_size, spacing, False)
    hyph = _best_size(text, path, weight, w, h, max_size, min_size, spacing, True)
    if hyph and (not plain or hyph[0] >= plain[0] * 1.6):
        size, lines = hyph
        f = _load(path, size, weight)
        return f, size, _balance(f, text, w, len(lines)), False
    if plain:
        size, lines = plain
        f = _load(path, size, weight)
        return f, size, _balance(f, text, w, len(lines), hyph=False), False
    size = int(min_size)
    f = _load(path, size, weight)
    return f, size, _break_long(f, _wrap(f, text, w), w), True


def _vertical(text, path, weight, w, h, max_size):
    """Kısa, tek kelimelik metni dikey (harf harf) yerleştirmek için en büyük boyut."""
    chars = [c for c in text if not c.isspace()]
    if h < 1.6 * w or len(text.split()) > 1 or not 2 <= len(chars) <= 10:
        return None
    best = None
    lo, hi = 6, int(max_size)
    while lo <= hi:
        mid = (lo + hi) // 2
        f = _load(path, mid, weight)
        if max(f.getlength(c) for c in chars) <= w and len(chars) * mid * 0.98 <= h:
            best, lo = (mid, f), mid + 1
        else:
            hi = mid - 1
    return best


# ---------------------------------------------------------------- balon şekline göre dizgi
def bubble_zone(arr, bmask):
    """Balonun yazı yazılabilir iç bölgesi: tam sayfa yerine yalnızca balonun etrafındaki kutuda hesaplanır."""
    import numpy as np
    x, y, w, h = cv2.boundingRect(bmask)
    if w < 12 or h < 12:
        return None
    k = max(2, int(min(w, h) * 0.05))
    p = 2 * k + 4
    x0, y0 = max(0, x - p), max(0, y - p)
    x1, y1 = min(bmask.shape[1], x + w + p), min(bmask.shape[0], y + h + p)
    sub_bm = np.ascontiguousarray(bmask[y0:y1, x0:x1])
    inner = cv2.erode(sub_bm, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    g = cv2.cvtColor(np.ascontiguousarray(arr[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    ink = ((g < 110) & (inner > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big = np.zeros(n, bool)
    big[1:] = st[1:, 4] >= max(30, (0.02 * min(w, h)) ** 2)
    ink = big[lab].astype(np.uint8)
    if ink.any():
        kk = max(3, k) | 1
        ink = cv2.dilate(ink, np.ones((kk, kk), np.uint8))
    out = np.zeros(bmask.shape, bool)
    out[y0:y1, x0:x1] = (inner > 0) & (ink == 0)
    return out


def _near_text(zone, box, meas):
    """Balon sınırı sızıntılı bulunduysa (açık renkli zemin, alttan açık patlama balonu) bölge
    gereğinden büyür ve yazı balonun dışına kayar. Bölge, orijinal yazının çevresiyle ve ona bağlı
    parçayla sınırlanır."""
    import numpy as np
    H, W = zone.shape
    x0, y0, x1, y1 = box
    th = float(meas.get("text_h") or 0) or 0.012 * H
    mx = max(0.6 * (x1 - x0), 3 * th)
    my = max(0.6 * (y1 - y0), 3 * th)
    win = np.zeros_like(zone)
    a0, b0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    a1, b1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
    win[b0:b1, a0:a1] = True
    z = (zone & win).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(z, connectivity=4)
    if n <= 1:
        return None
    ix0, iy0, ix1, iy1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    sub = lab[iy0:iy1, ix0:ix1]
    ids, cnt = np.unique(sub[sub > 0], return_counts=True)
    k = int(ids[cnt.argmax()]) if len(ids) else 1 + int(np.argmax(st[1:, 4]))
    return lab == k


def _band(zone, y0, y1, pad):
    """[y0, y1) satır bandında baştan sona boş olan en uzun yatay aralık."""
    import numpy as np
    H = zone.shape[0]
    y0, y1 = max(0, int(y0)), min(H, int(np.ceil(y1)))
    if y1 <= y0:
        return None
    col = zone[y0:y1].all(axis=0)
    if not col.any():
        return None
    d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    i = int(np.argmax(en - st))
    a, b = st[i] + pad, en[i] - pad
    return (a, b) if b - a > 4 else None


def _wrap_var(font, words, widths, hyph):
    """Her satırın kendi genişliği olan açgözlü satır kırma; sığmazsa None."""
    words = list(words)
    out, i = [], 0
    no_hyph = set()
    while words:
        if i >= len(widths):
            return None
        w = widths[i]
        cur = ""
        while words:
            nxt = words[0]
            t = (cur + ("" if nxt.startswith(GLUE) else " ") + nxt).strip() if cur else nxt
            if font.getlength(t.replace(GLUE, "")) <= w:
                cur = t
                words.pop(0)
                continue
            if not cur:
                word = words[0]
                hp = _hyphenate(font, word, w, min_letters=7) if hyph and id(word) not in no_hyph and \
                    not word.startswith(GLUE) else None
                if not hp:
                    return None
                cur = hp[0]
                words[0] = hp[1]
                no_hyph.add(id(words[0]))
            break
        out.append(cur.replace(GLUE, ""))
        i += 1
    return out


GLUE = "\u2060"          # sözcüğe boşluksuz yapışık parça ("SİLAH" + "!!!"): aynı satırdaysa boşluk konmaz


def _detach_marks(text):
    """Sözcük sonundaki ünlem/soru öbeği ("SİLAH!!!") gerekirse alt satıra inebilsin (orijinaldeki gibi
    "EVIL / GUN / !!!"): dar balonda uzun sözcük + ünlemler yüzünden yazı küçülmesin."""
    import re
    return re.sub(r"(\w)([!?]{2,})(?=\s|$)", "\\1 " + GLUE + "\\2", text)


def _try_layout(text, font, size, zone, cy, hyph, spacing=1.08):
    import numpy as np
    lh = size * spacing
    rows = np.flatnonzero(zone.any(axis=1))
    if len(rows) == 0:
        return None
    top, bot = rows[0], rows[-1] + 1
    words = text.split()
    total = font.getlength(text.replace(GLUE, ""))
    pad = max(1, int(size * 0.08))
    maxw = int(zone.any(axis=0).sum())
    n0 = max(1, int(total // max(1, maxw)))
    for n in range(n0, int((bot - top) // lh) + 1):
        hgt = n * lh
        c0 = min(max(cy, top + hgt / 2), bot - hgt / 2)
        step = max(2.0, lh / 2)
        offs = [0.0]
        for j in range(1, 12):
            offs += [j * step, -j * step]
        for o in offs:
            c = c0 + o
            if c - hgt / 2 < top or c + hgt / 2 > bot:
                continue
            t0 = c - hgt / 2
            bands = [_band(zone, t0 + i * lh, t0 + i * lh + size * 1.0, pad) for i in range(n)]
            if any(b is None for b in bands):
                continue
            widths = [b[1] - b[0] for b in bands]
            lines = _wrap_var(font, words, widths, hyph)
            if lines is None:
                continue
            # aynı satır sayısıyla daha dengeli (dar) yerleşim
            lo, hi = 0.5, 1.0
            for _ in range(7):
                mid = (lo + hi) / 2
                l2 = _wrap_var(font, words, [w * mid for w in widths], hyph)
                if l2 is not None and len(l2) == len(lines) and \
                        sum(x.endswith("-") for x in l2) <= sum(x.endswith("-") for x in lines):
                    hi = mid
                else:
                    lo = mid
            l2 = _wrap_var(font, words, [w * hi for w in widths], hyph)
            if l2 is not None and len(l2) == len(lines):
                lines = l2
            placed = None
            n_used = len(lines)
            if n_used < n:                         # boş kalan satırlar olursa bloğu ortala
                t1 = c - n_used * lh / 2
                bs = [_band(zone, t1 + i * lh, t1 + i * lh + size, pad) for i in range(n_used)]
                if all(b is not None and font.getlength(ln) <= b[1] - b[0] for b, ln in zip(bs, lines)):
                    placed = [(ln, (b[0] + b[1]) / 2, t1 + i * lh) for i, (b, ln) in enumerate(zip(bs, lines))]
            if placed is None:
                placed = [(ln, (b[0] + b[1]) / 2, t0 + i * lh) for i, (b, ln) in enumerate(zip(bands, lines))]
            return placed
    return None


def fit_zone(text, path, weight, zone, cy, max_size, min_size):
    """Balonun gerçek şekline göre en büyük yazı boyu ve satır yerleşimi (yalnızca balon diliminde çalışır)."""
    import numpy as np
    ys_z, xs_z = np.nonzero(zone)
    if not len(ys_z):
        return None
    zy0, zy1 = int(ys_z.min()), int(ys_z.max()) + 1
    zx0, zx1 = int(xs_z.min()), int(xs_z.max()) + 1
    sub_zone = np.ascontiguousarray(zone[zy0:zy1, zx0:zx1])
    sub_cy = cy - zy0

    def shift_res(r_):
        if not r_:
            return r_
        f_, sz_, pl_ = r_
        return f_, sz_, [(ln_, cx_ + zx0, y_ + zy0) for ln_, cx_, y_ in pl_]

    def best(hyph):
        lo, hi, res = int(min_size), max(int(min_size), int(max_size)), None
        while lo <= hi:
            mid = (lo + hi) // 2
            f = _load(path, mid, weight)
            pl = _try_layout(text, f, mid, sub_zone, sub_cy, hyph)
            if pl:
                res, lo = (f, mid, pl), mid + 1
            else:
                hi = mid - 1
        return res
    def centred(res, hyph):
        if not res:
            return res
        f, size, pl = res
        def off(p, sz):
            return abs((p[0][2] + p[-1][2] + sz) / 2 - sub_cy)
        if off(pl, size) <= 0.6 * size:
            return res
        for s2 in range(size - 1, max(int(min_size), int(size * 0.88)) - 1, -1):
            f2 = _load(path, s2, weight)
            p2 = _try_layout(text, f2, s2, sub_zone, sub_cy, hyph)
            if p2 and off(p2, s2) <= 0.6 * s2:
                return f2, s2, p2
        return res
    raw = best(False)
    plain = shift_res(centred(raw, False))
    if plain and raw[1] >= 0.85 * max_size:
        return plain
    hy = shift_res(centred(best(True), True))
    res = hy if hy and (not plain or hy[1] >= raw[1] * 1.25) else plain   # heceleme yalnızca belirgin büyük yazı için
    alt = _detach_marks(text)
    if alt != text and (res is None or res[1] < 0.85 * max_size):
        ra = fit_zone(alt, path, weight, zone, cy, max_size, min_readable=min_size) if False else fit_zone(alt, path, weight, zone, cy, max_size, min_size)
        if ra and (res is None or ra[1] >= res[1] * 1.2):
            return ra
    return res


def pick_style(r):
    """Gemini'nin söylediği stili, ölçülen kalınlıkla düzeltir."""
    st = r.get("font", "comic")
    wt = (r.get("meas") or {}).get("weight", 0)
    if wt:
        if st == "comic" and wt < 0.12:
            st = "comic_light"
        elif st == "comic_light" and wt > 0.24:
            st = "comic"
    if r.get("kind") == "narration" and r.get("font") not in fonts.BUILTIN:
        st = "serif"
    return st


def _lum(c):
    return 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]


def _ink_colors(r, meas, size):
    """Yazı rengi, kontur rengi, kontur kalınlığı.
    Renk tutarlılığı: ölçülen mürekkep rengi siyah-beyaz sayfada JPEG gürültüsü yüzünden gri ya da hafif
    renkli (kahverengi/mor) çıkabiliyordu; aynı sayfadaki yazılar farklı tonlarda görünüyordu. Artık
    renksiz (ya da siyah-beyaz sayfadaki) her yazı tam siyah ya da tam beyaza oturtulur; renkli mürekkep
    yalnızca renkli sayfada ve rengi belirginse korunur."""
    meas = meas or {}
    bg = meas.get("bg") or [255, 255, 255]
    bg_lum = _lum(bg)
    if meas.get("ink") is not None and not meas.get("wiped"):
        ink = tuple(int(v) for v in meas["ink"])
    elif r.get("color") == "white":
        ink = (255, 255, 255)
    elif r.get("color") == "black":
        ink = (0, 0, 0)
    else:
        ink = tuple(int(v) for v in (meas.get("ink") or (0, 0, 0)))
    chroma = max(ink) - min(ink)
    colored = chroma >= 60 and meas.get("page_color", True)
    if not colored:
        lum0 = _lum(ink)
        if r.get("color") in ("black", "white") and abs(lum0 - bg_lum) < 60:
            ink = (255, 255, 255) if r.get("color") == "white" else (0, 0, 0)   # ölçüm belirsiz: ipucu
        else:
            ink = (0, 0, 0) if lum0 <= bg_lum else (255, 255, 255)
    lum = _lum(ink)
    if not meas.get("flat", True) and abs(lum - bg_lum) < 75:
        ink = (255, 255, 255) if bg_lum < 128 else (0, 0, 0)
        lum = _lum(ink)
    stroke_fill = (0, 0, 0) if lum > 128 else (255, 255, 255)
    stroke = 0 if meas.get("flat", True) else max(2, round(size / 9))
    return tuple(ink), stroke_fill, stroke


def _paint(img, r, meas, f, size, placed, glyphwise=False):
    """placed: [(satır, merkez_x, üst_y)] sayfa koordinatında.
    glyphwise=True: eğiklik her satıra/harfe ayrı uygulanır (dikey dizilen yazı sütun boyunca kaymasın)."""
    if glyphwise and r.get("slant") and len(placed) > 1:
        for item in placed:
            _paint(img, r, meas, f, size, [item])
        return
    ink, stroke_fill, stroke = _ink_colors(r, meas, size)
    if not glyphwise and len(placed) > 1:
        placed = _declash(f, size, placed, stroke)
    W, H = img.size
    m = int(size * 0.6) + stroke + 2
    wid = max(f.getlength(ln) for ln, _, _ in placed)
    lx0 = max(0, int(min(cx for _, cx, _ in placed) - wid / 2 - m))
    ly0 = max(0, int(min(y for _, _, y in placed) - m))
    lx1 = min(W, int(max(cx for _, cx, _ in placed) + wid / 2 + m))
    ly1 = min(H, int(max(y for _, _, y in placed) + size * 1.3 + m))
    if lx1 - lx0 < 2 or ly1 - ly0 < 2:
        return
    layer = Image.new("RGBA", (lx1 - lx0, ly1 - ly0), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for ln, cx, y in placed:
        if isinstance(f, _Condensed):             # satır tam genişlikte çizilip yatayda daraltılır
            tw = int(f.f.getlength(ln)) + 2 * m
            th = int(size * 1.3) + 2 * m
            tmp = Image.new("RGBA", (max(2, tw), max(2, th)), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((tw / 2, m), ln, font=f.f, fill=ink + (255,), anchor="ma",
                                     stroke_width=stroke, stroke_fill=stroke_fill)
            nw = max(2, int(round(tw * f.s)))
            tmp = tmp.resize((nw, tmp.height), Image.LANCZOS)
            px, py = int(round(cx - lx0 - nw / 2)), int(round(y - ly0 - m))
            layer.alpha_composite(tmp, (max(0, px), max(0, py)),
                                  (max(0, -px), max(0, -py)))
            continue
        d.text((cx - lx0, y - ly0), ln, font=f, fill=ink + (255,), anchor="ma",
               stroke_width=stroke, stroke_fill=stroke_fill)
    if r.get("slant"):
        sh = 0.22
        layer = layer.transform(layer.size, Image.AFFINE, (1, sh, -sh * layer.height / 2, 0, 1, 0), Image.BICUBIC)
    try:
        ang = max(-45.0, min(45.0, float(r.get("angle") or 0.0)))
    except (TypeError, ValueError):
        ang = 0.0
    if abs(ang) >= 2.0:
        # Eğik yazı (tabela, not, çizime yaslanmış yazı): yazı katmanı kendi merkezi etrafında döndürülür.
        # angle sayfa koordinatında (y aşağı) saat yönünde derecedir; PIL saat yönünün tersine döndürür.
        cx_l, cy_l = lx0 + layer.width / 2, ly0 + layer.height / 2
        layer = layer.rotate(-ang, resample=Image.BICUBIC, expand=True)
        px, py = int(round(cx_l - layer.width / 2)), int(round(cy_l - layer.height / 2))
        img.paste(layer, (px, py), layer)
        return
    img.paste(layer, (lx0, ly0), layer)


def _line_profile(f, size, ln, cx, stroke):
    """Satırın sütun sütun (sayfa x'inde) en üst/en alt mürekkep satırı, satır üstüne (y) göre."""
    import numpy as np
    base = f.f if isinstance(f, _Condensed) else f
    sc = f.s if isinstance(f, _Condensed) else 1.0
    m = int(size * 0.6) + stroke + 2
    tw, th = int(base.getlength(ln)) + 2 * m, int(size * 1.3) + 2 * m
    im = Image.new("L", (max(2, tw), max(2, th)), 0)
    ImageDraw.Draw(im).text((tw / 2, m), ln, font=base, fill=255, anchor="ma", stroke_width=stroke, stroke_fill=255)
    a = np.asarray(im) > 60
    cols = np.nonzero(a.any(axis=0))[0]
    prof = {}
    for c in cols:
        rows = np.nonzero(a[:, c])[0]
        x = int(round(cx + (c - tw / 2) * sc))
        t, b = rows[0] - m, rows[-1] - m
        if x in prof:
            t, b = min(t, prof[x][0]), max(b, prof[x][1])
        prof[x] = (t, b)
    return prof


def _declash(f, size, placed, stroke):
    """Alt satırın şapkası/noktası (Ğ Ü İ) üst satırın harfine (S, Ç, Ş çengeli) değecek kadar yakınsa
    (Ğ'nin şapkası S'nin altında "Ş" gibi görünüyordu) o satır ve altındakiler biraz aşağı itilir; blok
    yine ortada kalır."""
    try:
        profs = [_line_profile(f, size, ln, cx, stroke) for ln, cx, _ in placed]
    except Exception:
        return placed
    need = max(3.0, 0.16 * size)
    reach = max(1, int(0.12 * size))
    ys = [y for _, _, y in placed]
    shift = 0.0
    out_y = [ys[0]]
    for i in range(1, len(placed)):
        y_prev, y_cur = out_y[-1], ys[i] + shift
        a, b = profs[i - 1], profs[i]
        gap = None
        for x, (t, _) in b.items():
            for dx in range(-reach, reach + 1):
                if x + dx in a:
                    g = (y_cur + t) - (y_prev + a[x + dx][1])
                    gap = g if gap is None else min(gap, g)
        if gap is not None and gap < need:
            shift += min(need - gap, 0.3 * size)
        out_y.append(ys[i] + shift)
    if shift <= 0:
        return placed
    return [(ln, cx, y - shift / 2) for (ln, cx, _), y in zip(placed, out_y)]


def _size_limits(r, meas, H, aw, ah):
    th = meas.get("text_h") or 0
    hint = th / 0.72 if th >= 7 else ah * 0.5
    base = H * 0.012                                  # okunabilir yazı boyu (2200 px sayfada ~26 px)
    max_size = max(10, min(ah, max(hint * 1.25, base))) * float(r.get("size_mul", 1.0))
    min_readable = max(7, min(int(base * 0.6), int(aw / 4.5)))
    return max_size, min_readable


def _trim_edges(arr, box, bg, max_frac=0.15):
    """Silinmiş (temiz) kutunun kenarı balon çizgisinin üstüne denk geliyorsa (OCR kutusu çizgiye kadar
    uzanmış) o kenar çizginin iç tarafına çekilir; yazı çizgiye binmez. Kutunun içi temiz değilse
    (çizim üstündeki yazı) dokunulmaz."""
    import numpy as np
    x0, y0, x1, y1 = [int(v) for v in box]
    sub = arr[y0:y1, x0:x1].astype(np.int16)
    if sub.size == 0:
        return box
    d = np.abs(sub - np.array(bg, np.int16)).mean(axis=-1) > 60
    if d.mean() > 0.12:
        return box
    h, w = d.shape
    l, r, t, b = 0, w, 0, h
    while l < max_frac * w and d[t:b, l].mean() >= 0.25:
        l += 1
    while w - r < max_frac * w and d[t:b, r - 1].mean() >= 0.25:
        r -= 1
    while t < max_frac * h and d[t, l:r].mean() >= 0.25:
        t += 1
    while h - b < max_frac * h and d[b - 1, l:r].mean() >= 0.25:
        b -= 1
    if (l, r, t, b) == (0, w, 0, h):
        return box
    m = 2                                             # çizginin iç kenarından küçük bir pay
    return (x0 + l + (m if l else 0), y0 + t + (m if t else 0), x0 + r - (m if r < w else 0), y0 + b - (m if b < h else 0))


def _rect_layout(img, r, meas, box, text, path, weight):
    """Dikdörtgen alana dizgi (balonu bilinmeyen metinler); (font, boy, yerleşim, taştı mı) ya da None."""
    import numpy as np
    W, H = img.size
    try:
        box = _trim_edges(np.asarray(img), box, meas.get("bg", [255, 255, 255]))
    except Exception:
        pass
    x0, y0, x1, y1 = box
    if meas.get("flat"):
        x0, y0, x1, y1 = grow_box(np.asarray(img), box, meas.get("bg", [255, 255, 255]))
    else:
        # Kutu yalnızca zemin rengindeki taraflara büyütülür: kutunun kenarı balon çizgisine ya da çizime
        # dayalıysa yazı o tarafa taşmaz (yazı çizginin üstüne binmesin). Hiçbir tarafa büyüyemiyorsa
        # (çizim üstündeki yazı) eskisi gibi her yana biraz pay verilir.
        bw, bh = x1 - x0, y1 - y0
        g = grow_box(np.asarray(img), box, meas.get("bg", [255, 255, 255]), max_grow=1 / 12)
        if tuple(g) != tuple(box):
            x0, y0, x1, y1 = g
        else:
            x0, y0, x1, y1 = max(0, x0 - bw // 12), max(0, y0 - bh // 12), min(W, x1 + bw // 12), min(H, y1 + bh // 12)
    pad_ratio = 0.02 if (x1 - x0) < 90 else 0.06
    mw, mh = (x1 - x0) * pad_ratio, (y1 - y0) * pad_ratio
    aw, ah = (x1 - x0) - 2 * mw, (y1 - y0) - 2 * mh
    if aw < 8 or ah < 8:
        return None
    max_size, min_readable = _size_limits(r, meas, H, aw, ah)
    f, size, lines, overflow = fit(text, path, weight, aw, ah, max_size, min_size=min_readable)
    if not meas.get("flat", True):
        _s = max(2, round(size / 9))
        if aw - 2 * _s >= 8 and ah - 2 * _s >= 8:
            f, size, lines, overflow = fit(text, path, weight, aw - 2 * _s, ah - 2 * _s, max_size, min_size=min_readable)
    lh = size * 1.08
    vert = _vertical(text, path, weight, aw, ah, max_size)
    if vert and vert[0] >= size * 1.3:
        size, f = vert
        lines = [c for c in text if not c.isspace()]
        lh, overflow = size * 0.98, False
    cx = (x0 + x1) / 2
    y = (y0 + y1) / 2 - len(lines) * lh / 2
    return f, size, [(ln, cx, y + i * lh) for i, ln in enumerate(lines)], overflow


def _bubble_solidity(bmask):
    cnts, _ = cv2.findContours(bmask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 1.0
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(cv2.contourArea(c) / hull) if hull else 1.0


def _oval_zone(zone, box):
    """Dikenli/çizgili ya da kenarı açık balonlar için görünmez oval sınır (yalnızca kutu diliminde hesaplanır)."""
    import numpy as np
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax0, ay0 = max(6.0, (x1 - x0) / 2 * 1.1), max(6.0, (y1 - y0) / 2 * 1.1)
    H, W = zone.shape
    sx0 = max(0, int(cx - ax0 * 2.1) - 2); sy0 = max(0, int(cy - ay0 * 2.1) - 2)
    sx1 = min(W, int(cx + ax0 * 2.1) + 3); sy1 = min(H, int(cy + ay0 * 2.1) + 3)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    sub_z = zone[sy0:sy1, sx0:sx1]
    sh, sw = sub_z.shape
    lcx, lcy = int(cx) - sx0, int(cy) - sy0
    best = None
    for k in np.arange(0.5, 2.01, 0.05):
        m = np.zeros((sh, sw), np.uint8)
        cv2.ellipse(m, (lcx, lcy), (int(ax0 * k), int(ay0 * k)), 0, 0, 360, 1, -1)
        a = int(m.sum())
        if not a:
            continue
        inside = float((sub_z & (m > 0)).sum()) / a
        if inside < 0.97:
            break
        best = m > 0
    if best is None:
        return None
    out = np.zeros((H, W), bool)
    out[sy0:sy1, sx0:sx1] = sub_z & best
    return out


def _zone_layout(img, r, meas, box, text, path, weight, bmask, cap=None):
    import numpy as np
    W, H = img.size
    zone = bubble_zone(np.asarray(img), bmask)
    if zone is not None and zone.any():
        # Düzgün kenarlı, yazıya göre makul büyüklükte kapalı balonda bölge kısıtlanmaz: çeviri balonun
        # tamamına ortalanır (ör. "YES! IT / WORKED!" balonunda yazı üst kısımda kalmasın).
        bx, by, bw, bh = cv2.boundingRect(bmask.astype(np.uint8))
        tarea = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        if not (_bubble_solidity(bmask) >= 0.9 and bw * bh <= 20 * tarea):
            zone = _near_text(zone, box, meas)
    if zone is None or not zone.any():
        return None
    ys, xs = np.nonzero(zone)
    zw, zh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    max_size, min_readable = _size_limits(r, meas, H, zw * 0.9, zh * 0.9)
    if cap:                                           # ikili balon: parçalar aynı boyda yazılsın
        max_size = max(min_readable, min(max_size, cap))
    # Düzgün kenarlı (kapalı) balonda yazı balonun kendi şeklinin ortasına dizilir: yamuk/eğik balonda
    # satırlar balonun ağırlık merkezine göre ortalanır. Kenarı dikenli/çizgili/açık balonda (bulunan
    # şekil güvenilmez) eskisi gibi orijinal yazının yerine yakın kalır ve oval sınır da denenir.
    regular = _bubble_solidity(bmask) >= 0.9
    bcy = (box[1] + box[3]) / 2
    if regular:                                       # balonun en dolgun kısmına ağırlık veren orta nokta (yalnızca dilimde)
        zy0_, zy1_ = max(0, int(ys.min()) - 1), min(H, int(ys.max()) + 2)
        zx0_, zx1_ = max(0, int(xs.min()) - 1), min(W, int(xs.max()) + 2)
        dist = cv2.distanceTransform(zone[zy0_:zy1_, zx0_:zx1_].astype(np.uint8), cv2.DIST_L2, 3)[ys - zy0_, xs - zx0_]
        cy = float((ys * dist).sum() / max(1e-6, dist.sum()))
    else:
        cy = 0.4 * float(ys.mean()) + 0.6 * min(max(bcy, ys.min()), ys.max())
    res = fit_zone(text, path, weight, zone, cy, max_size, min_readable)
    if not regular or res is None:                    # dikenli/çizgili/açık balonlar için oval sınır dene
        oz = _oval_zone(zone, box)
        if oz is not None and oz.any():
            oys = np.nonzero(oz)[0]
            ores = fit_zone(text, path, weight, oz, float(oys.mean()), max_size, min_readable)
            if ores and (not res or ores[1] >= 0.95 * res[1]):
                return ores
    return res


# ---------------------------------------------------------------- ikili (birleşik) balonlar
def _cut_once(sub, tb, tin):
    """Balon maskesini en iyi iç köşe (girinti) çiftinden çizilen düz bir kesimle ikiye ayırır.
    İkili balonlar ister birbirine geçmiş iki kutu, ister dar boyunlu iki yuvarlak olsun, birleştikleri
    yerde iki girinti vardır. Dönüş: (parça1, parça2) ya da None."""
    import numpy as np
    h, w = sub.shape
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c0 = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c0, 2.0, True)
    if len(c) < 5:
        return None
    try:
        hull = cv2.convexHull(c, returnPoints=False)
        defs = cv2.convexityDefects(c, hull)
    except cv2.error:
        return None
    A = float(sub.sum())
    min_depth = max(8.0, 0.06 * min(h, w))
    pts = [] if defs is None else [tuple(int(v) for v in c[f][0]) for _, _, f, dep in defs.reshape(-1, 4)
                                   if dep / 256.0 >= min_depth]
    hp0 = cv2.convexHull(c0)

    def depth(pt):                                     # iç köşenin dışbükey zarftan uzaklığı
        return cv2.pointPolygonTest(hp0, (float(pt[0]), float(pt[1])), True)
    strong = max(10.0, 0.08 * min(h, w))
    # Aynı dışbükey zarf kenarında birden çok girinti olabilir (üç kutulu balon); convexityDefects yalnızca
    # en derinini verir. Sadeleştirilmiş çokgenin içe dönük (>180°) köşeleri de aday sayılır.
    poly = cv2.approxPolyDP(c0, max(2.0, 0.01 * cv2.arcLength(c0, True)), True).reshape(-1, 2).astype(float)
    hp = cv2.convexHull(c0)
    if len(poly) >= 4:
        sa = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        for k in range(len(poly)):
            a_, b_, c_ = poly[k - 1], poly[k], poly[(k + 1) % len(poly)]
            cr = (b_[0] - a_[0]) * (c_[1] - b_[1]) - (b_[1] - a_[1]) * (c_[0] - b_[0])
            if cr * sa < 0:
                pt = (int(b_[0]), int(b_[1]))
                if cv2.pointPolygonTest(hp, (float(pt[0]), float(pt[1])), True) >= 0.5 * min_depth:
                    if all(np.hypot(pt[0] - q[0], pt[1] - q[1]) > 6 for q in pts):
                        pts.append(pt)
    if len(pts) < 2:
        return None
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            p, q = pts[i], pts[j]
            # iki ucu da belirgin girinti olmalı: tek balonun kuyruk dibi ile tırtıklı kenarı arası kesilmesin
            if min(depth(p), depth(q)) < strong:
                continue
            L = float(np.hypot(p[0] - q[0], p[1] - q[1]))
            if L < 4:
                continue
            ln = np.zeros_like(sub)
            cv2.line(ln, p, q, 1, 1)
            if float((ln & sub).sum()) < 0.85 * ln.sum():     # kesim balonun içinden geçmeli
                continue
            cut = sub.copy()
            cv2.line(cut, p, q, 0, 3)
            n, lab, st, _ = cv2.connectedComponentsWithStats(cut, connectivity=4)
            if n < 3:
                continue
            big = sorted(range(1, n), key=lambda k: -st[k, 4])[:2]
            a1, a2 = st[big[0], 4], st[big[1], 4]
            if a2 < 0.15 * A:
                continue
            parts = [(cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)) & sub) for k in big]
            if any(float((P & tb).sum()) < 0.1 * tin for P in parts):
                continue
            score = L / np.sqrt(min(a1, a2))
            if score > 1.6:                                   # kesim parçalara göre çok uzun: tek balon
                continue
            if best is None or score < best[0]:
                best = (score, parts)
    return None if best is None else best[1]


def split_lobes(bmask, box, rtl=True, max_lobes=3):
    """Birleşik (ikili) balonu parçalarına ayırır: birbirine geçmiş kutular ya da dar boyunla bağlı
    yuvarlaklar. Orijinal yazı birden çok parçaya yayılmıyorsa ya da balon tek parçaysa None.
    Dönüş: okuma sırasına göre (üstteki önce; aynı hizadaysa rtl'de sağdaki önce)
    [(parça maskesi, yazının bu parçadaki payı, alan payı)]."""
    import numpy as np
    bm = (bmask > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(bm)
    if w < 30 or h < 30:
        return None
    pad = 3
    sub = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    sub[pad:pad + h, pad:pad + w] = bm[y:y + h, x:x + w]
    A = float(sub.sum())
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    if not hull or A / hull > 0.93:                   # bükey (tek parça) balon
        return None
    tb = np.zeros_like(sub)
    # box: metnin kutusu ya da satır kutularının listesi (satır satır daha doğru: kutular arası boşluk sayılmaz)
    for bx0, by0, bx1, by1 in (box if box and not np.isscalar(box[0]) else [box]):
        tb[max(0, int(by0 - y + pad)):max(0, int(by1 - y + pad)), max(0, int(bx0 - x + pad)):max(0, int(bx1 - x + pad))] = 1
    tb &= sub
    tin = float(tb.sum())
    if tin <= 0:
        return None
    lobes = [sub]
    changed = True
    while changed and len(lobes) < max_lobes:
        changed = False
        for i, L in enumerate(lobes):
            if float(L.sum()) < 0.3 * A:
                continue
            r_ = _cut_once(L, tb, tin)
            if r_:
                lobes[i:i + 1] = list(r_)
                changed = True
                break
    if len(lobes) < 2:
        return None
    lobes = [L for L in lobes if float((L & tb).sum()) >= 0.1 * tin]
    if len(lobes) < 2:
        return None
    for L in lobes:
        lc, _ = cv2.findContours(L, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lc = max(lc, key=cv2.contourArea)
        lh = cv2.contourArea(cv2.convexHull(lc))
        if not lh or float(L.sum()) / lh < 0.75:     # parçalar düzgün olmalı (dikenli balon değil)
            return None
    info = []
    for L in lobes:
        ys, xs = np.nonzero(L)
        info.append((ys.mean(), xs.mean(), ys.max() - ys.min()))
    hmax = max(i[2] for i in info)

    def key(i):
        # dikeyde belirgin fark varsa üstteki önce; yoksa yatay sıra (manga: sağdaki önce)
        return (round(info[i][0] / max(1.0, 0.25 * hmax)), -info[i][1] if rtl else info[i][1])
    order = sorted(range(len(lobes)), key=key)
    out = []
    for i in order:
        full = np.zeros_like(bm)
        full[y:y + h, x:x + w] = lobes[i][pad:pad + h, pad:pad + w]
        out.append((full, float((lobes[i] & tb).sum()) / tin, float(lobes[i].sum()) / A))
    return out


def split_text(text, fracs):
    """Metni len(fracs) parçaya böler; tercihen cümle sonlarından (. ! ? …), yoksa virgül/tireden,
    o da yoksa kelime arasından. fracs: her parçanın hedef payı. Bölünemezse None."""
    import re
    words = text.split()
    if len(words) < len(fracs):
        return None
    total = float(len(text))
    cands = []                                         # (karakter konumu, ceza)
    pos = 0
    for i, wd in enumerate(words[:-1]):
        pos += len(wd)
        nxt = words[i + 1]
        if re.search(r"[.!?…]$", wd) or nxt.startswith(("...", "…")):
            pen = 0.0
        elif re.search(r"[,;:—–-]$", wd):
            pen = 0.12
        else:                                          # cümle ortasından bölünmez
            pos += 1
            continue
        cands.append((pos, i + 1, pen))
        pos += 1
    if not cands:
        return None
    cuts, acc, last = [], 0.0, -1
    for f in fracs[:-1]:
        acc += f
        best = None
        for p, wi, pen in cands:
            if wi <= last:
                continue
            sc = abs(p / total - acc) + pen
            if best is None or sc < best[0]:
                best = (sc, wi)
        if best is None or best[0] > 0.6:
            return None
        cuts.append(best[1])
        last = best[1]
    parts, prev = [], 0
    for c_ in cuts + [len(words)]:
        parts.append(" ".join(words[prev:c_]))
        prev = c_
    return parts if all(parts) else None


def _draw_lobes(img, r, meas, box, text, path, weight, bmask):
    """İkili balon: metin parçalara bölünüp her biri kendi yuvarlağına yazılır. Olmazsa None."""
    import numpy as np
    lobes = split_lobes(bmask, box)
    if not lobes:
        return None
    # Yazısı silinmiş gerçek balonun içi boştur; içinde çizim kalan "balon" (yüz, tabela, açık zemin)
    # parçalanmaz.
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    for L, _, _ in lobes:
        x, y, w, h = cv2.boundingRect(L)
        k = max(2, int(min(w, h) * 0.06))
        inner = cv2.erode(L, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        n = int(inner.sum())
        if not n or float(((g < 110) & inner).sum()) / n > 0.015:
            return None
    fr = [0.6 * t + 0.4 * a for _, t, a in lobes]
    s_ = sum(fr)
    parts = split_text(text, [f / s_ for f in fr])
    if not parts:
        return None
    W, H = img.size

    def sub_box(L):
        ys, xs = np.nonzero(L)
        lx0, ly0, lx1, ly1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        ix0, iy0, ix1, iy1 = max(lx0, box[0]), max(ly0, box[1]), min(lx1, box[2]), min(ly1, box[3])
        if ix1 - ix0 > 4 and iy1 - iy0 > 4:
            return (int(ix0), int(iy0), int(ix1), int(iy1))
        return (int(lx0), int(ly0), int(lx1), int(ly1))

    boxes = [sub_box(L) for L, _, _ in lobes]
    res = [_zone_layout(img, r, meas, b, t, path, weight, L) for (L, _, _), b, t in zip(lobes, boxes, parts)]
    if any(z is None for z in res):
        return None
    cap = min(z[1] for z in res)
    if max(z[1] for z in res) > 1.08 * cap:           # parçalar aynı yazı boyunda olsun
        res2 = [_zone_layout(img, r, meas, b, t, path, weight, L, cap=cap)
                for (L, _, _), b, t in zip(lobes, boxes, parts)]
        if all(z is not None for z in res2):
            res = res2
    return res


def _orig_vertical(r, box):
    """Orijinal yazı harf harf alt alta mı dizilmiş? (uzun ince kutu, tek kelime ya da tek tek harfler)"""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), y1 - y0
    toks = str(r.get("src", "")).split()
    if not toks or bh < 2.2 * bw:
        return False
    if r.get("vbubble") or _single_column(r, box) or (bh >= 3.0 * bw and len(toks) <= 2):
        return True
    return len(toks) == 1 or max(len(t) for t in toks) <= 2


def _single_column(r, box):
    """Kutu tek harf genişliğinde ve çok uzun: orijinal yazı (birden çok kelime olsa da) harf harf alt alta."""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), y1 - y0
    th = float((r.get("meas") or {}).get("text_h") or 0)
    return bool(th) and bw <= 1.6 * th and bh >= 3 * bw


def _vertical_layout(img, r, meas, box, text, path, weight, bmask):
    """Orijinali dikey dizilmiş yazıyı çeviride de harf harf alt alta dizer; olmazsa None.
    Tek kelime her zaman; dikenli ince balonda (vbubble) birden çok kelime de (kelimeler arası boşlukla)."""
    import numpy as np
    words = text.split()
    if not words or not _orig_vertical(r, box) or (len(words) > 1 and not (r.get("vbubble") or _single_column(r, box))):
        return None
    seq = []
    for k, wd in enumerate(words):
        if k:
            seq.append(" ")
        seq += list(wd)
    if not 2 <= len(seq) <= 18:
        return None
    W, H = img.size
    x0, y0, x1, y1 = box
    vzone = None
    if bmask is not None:
        try:
            zone = bubble_zone(np.asarray(img), bmask)
            if zone is not None and zone.any():
                vzone = zone
                ys, xs = np.nonzero(zone)
                # balonun yazının bulunduğu sütundaki kısmı (yatayda kutu çevresi, dikeyde balonun tamamı)
                zx0, zx1 = xs.min(), xs.max() + 1
                cx_ = (x0 + x1) / 2
                half = max((x1 - x0) * 0.75, 1)
                x0, x1 = int(max(zx0, cx_ - half)), int(min(zx1, cx_ + half))
                col = zone[:, x0:x1].any(axis=1)
                if col.any():
                    rows = np.nonzero(col)[0]
                    y0, y1 = int(rows.min()), int(rows.max()) + 1
        except Exception:
            pass
    if vzone is None:
        # Balonu bulunamamış dikey yazı (ince dikdörtgen kutu): kutu, silinmiş yazının hemen üstündeki ve
        # altındaki boş zemine doğru uzatılır; çeviri orijinalden uzunsa harfler küçülmek yerine o boşluğa yayılır.
        try:
            g_ = np.asarray(img.convert("L"))
            bw_ = x1 - x0
            cx0_, cx1_ = max(0, int(x0 - 0.3 * bw_)), min(W, int(x1 + 0.3 * bw_) + 1)
            bg_l = float(np.mean(meas.get("bg", [255, 255, 255])))

            def clean_row(yy):
                row = g_[yy, cx0_:cx1_].astype(np.int16)
                return row.size and float((np.abs(row - bg_l) <= 25).mean()) >= 0.97

            lim = int(0.6 * (y1 - y0))
            yy = y0 - 1
            while yy >= 0 and y0 - yy <= lim and clean_row(yy):
                yy -= 1
            ny0 = yy + 1
            yy = y1
            while yy < H and yy - y1 < lim and clean_row(yy):
                yy += 1
            ny1 = yy
            m_ = max(2, int(0.15 * bw_))                # boşluğun kenarındaki çizgiye yapışmasın
            if ny0 < y0:
                y0 = ny0 + m_
            if ny1 > y1:
                y1 = ny1 - m_
        except Exception:
            pass
    aw, ah = (x1 - x0) * 0.9, (y1 - y0) * 0.92
    if aw < 6 or ah < 12 or ah < 1.6 * aw:
        return None
    max_size, _ = _size_limits(r, meas, H, aw, ah)
    n_src = max(1, sum(1 for c in str(r.get("src", "")) if not c.isspace()))
    cap = 1.15 * (box[3] - box[1]) / n_src          # orijinal harf boyu kadar: kısa çeviri dev harflerle yazılmaz
    # Büyük harfte alt uzantı yoktur: harfler orijinaldeki gibi sık dizilir (dar sütunda yazı küçülmesin)
    vf = 0.86 if text == tr_upper(text) else 0.98
    hi_size = int(max(8, min(max(max_size, aw), cap)))
    # Üstü noktalı/işaretli harf (İ, Ö, Ü, Ğ) üstteki harfin hemen altına binince "Sİ" "Şİ" gibi okunur:
    # bu harflerden önce biraz boşluk bırakılır.
    TALL = set("İÖÜĞÂÎÛ")
    units = sum(0.5 if c == " " else (1.18 if c in TALL else 1.0) for c in seq)
    cx0 = (x0 + x1) / 2
    pad = max(4, int((x1 - x0) * 0.6))
    cols0 = max(0, int(x0 - pad))

    def span(ya, yb, cx):
        """Balonun ya..yb satırlarındaki iç genişliği: (merkez, genişlik). Dikenli/eğik balonda her harf
        o yüksekliğin ortasına konur, böylece yazı balonun şeklini izler ve kenara taşmaz."""
        if vzone is None:
            return cx, aw
        a, b = max(0, int(ya)), min(vzone.shape[0], int(yb) + 1)
        if b <= a:
            return None
        band = vzone[a:b, cols0:min(vzone.shape[1], int(x1 + pad))]
        ok = band.mean(axis=0) >= 0.85
        if not ok.any():
            return None
        runs, start = [], None
        for i, v in enumerate(list(ok) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                runs.append((start, i))
                start = None
        rel = cx - cols0
        s0, s1 = min(runs, key=lambda t: 0 if t[0] <= rel <= t[1] else min(abs(t[0] - rel), abs(t[1] - rel)) + 1e-3 - (t[1] - t[0]) * 1e-6)
        return cols0 + (s0 + s1) / 2, float(s1 - s0)

    def place(f, size):
        lh = size * vf
        y = (y0 + y1) / 2 - units * lh / 2
        out, cx = [], cx0
        for c in seq:
            if c == " ":
                y += lh * 0.5
                continue
            if c in TALL and out:
                y += lh * 0.18
            sp = span(y + 0.12 * size, y + 0.88 * size, cx)
            if sp is None or f.getlength(c) > sp[1] * 0.94:
                return None
            cx = sp[0]
            out.append((c, cx, y))
            y += lh
        return out

    best, lo, hi = None, 6, hi_size
    while lo <= hi:
        mid = (lo + hi) // 2
        f = fonts.load(path, mid, weight)
        pl = None
        if max(f.getlength(c) for c in seq if c != " ") <= aw and units * mid * vf <= ah:
            pl = place(f, mid)
        if pl:
            best, lo = (mid, f, pl), mid + 1
        else:
            hi = mid - 1
    if not best:
        return None
    size, f, placed = best
    if vzone is not None and len(placed) > 2:
        # harf merkezleri yumuşatılır: tek bir diken yüzünden harf yana sıçramasın
        xs = [p[1] for p in placed]
        sm = [sum(xs[max(0, i - 1):i + 2]) / len(xs[max(0, i - 1):i + 2]) for i in range(len(xs))]
        placed2 = [(c, sx, y) for (c, _, y), sx in zip(placed, sm)]
        if all((lambda sp: sp is not None and abs(sx - sp[0]) + f.getlength(c) / 2 <= sp[1] / 2)(
                span(y + 0.12 * size, y + 0.88 * size, sx)) for c, sx, y in placed2):
            placed = placed2
    return f, size, placed


def draw_region(img, r, font_map=None, bmask=None, guess=False, split=True):
    """bmask: metnin balonu (yazı balonun gerçek şekline göre dizilir).
    guess=True: balon sonradan tahmin edildi; balon şekli ancak yazıyı küçültmüyorsa kullanılır.
    split=False: bmask zaten bu yazının payına ayrılmış; ikili balon diye yeniden bölünmez (ayırma
    çizgisinin köşesi girinti sanılıp yazı ikiye bölünüyordu)."""
    W, H = img.size
    meas = r.get("meas") or {}
    box = to_px(r["box"], W, H)
    text = fix_typos(" ".join(r["tr"].split()))
    if r.get("caps", True):
        text = tr_upper(text)
    path, weight = fonts.resolve(pick_style(r), font_map)
    text = " ".join(fonts.clean_text(text, path).split()) or text
    try:
        vz = _vertical_layout(img, r, meas, box, text, path, weight, bmask)
    except Exception:
        vz = None
    if vz is not None:                                # orijinali dikey tek kelime: çeviri de dikey dizilir
        _paint(img, r, meas, *vz, glyphwise=True)
        return False
    res = _plan_layout(img, r, meas, box, text, path, weight, bmask, guess, split)
    want = float(meas.get("text_h") or 0) / 0.72         # orijinal yazının yaklaşık punto boyu
    size0 = min(z[1] for z in res[0]) if res and res[0] else 0
    if res and want >= 10 and size0 < 0.85 * want:
        # Çeviri balona ancak orijinalden belirgin küçük sığdı: harfler yatayda daraltılarak yeniden denenir;
        # yazı en az %12 büyüyorsa daraltılmış hali kullanılır (dar balonda minicik yazı kalmasın).
        _COND[0] = 0.82
        try:
            res2 = _plan_layout(img, r, meas, box, text, path, weight, bmask, guess, split)
        except Exception:
            res2 = None
        finally:
            _COND[0] = None
        if res2 and res2[0] and min(z[1] for z in res2[0]) >= 1.12 * size0:
            res = res2
    if not res:
        return False
    for z_ in res[0]:
        _paint(img, r, meas, *z_)
    return res[1]


def _plan_layout(img, r, meas, box, text, path, weight, bmask, guess, split):
    """Yatay dizgi planı: ([(font, boy, yerleşim), ...], taştı mı) ya da None (çizmez)."""
    if bmask is not None and not guess and split and r.get("link") is None:   # parça zaten ayrılmış: yeniden bölünmez
        try:
            parts = _draw_lobes(img, r, meas, box, text, path, weight, bmask)
        except Exception:
            parts = None
        if parts:
            return list(parts), False
    z = _zone_layout(img, r, meas, box, text, path, weight, bmask) if bmask is not None else None
    if z is not None and not guess:
        return [z], False
    rect = _rect_layout(img, r, meas, box, text, path, weight)
    if z is not None and (rect is None or z[1] >= 0.9 * rect[1]):
        return [z], False
    if rect is None:
        return None
    f, size, placed, overflow = rect
    return [(f, size, placed)], overflow
