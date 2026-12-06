"""Yerel CPU metin algılama: RapidOCR (önerilen) veya Tesseract."""
import os
import re
import shutil
import statistics
import numpy as np
import cv2
from PIL import Image

WIN_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]

SKIP_COLOR_PAGES = True
COLOR_SAT_RATIO = 0.18
ONLY_NARRATION_OUTSIDE_BUBBLES = True
LIGHT_T = 200
DARK_T = 65
KEEP_PLAIN_BACKGROUND_TEXT = True
KEEP_UNCLOSED_BUBBLES = True
SFX_H = 2.2
BUBBLE_TOL = 0.7
KEEP_STYLIZED_DIALOGUE = True
TILT_SKIP_DEG = 10.0      # bu açıdan eğik satırlar tabela/efekt sayılır
STYLIZED_MIN_H = 1.25
STYLIZED_MAX_H = 8.0
KEEP_SCREENTONE_DIALOGUE = True
DEBUG_FILTER = False
BOX_FILL = 0.86
IGNORE_TEXT = [r"#\w+", r"@\w+", r"https?://", r"\bwww\."]

UNCLOSED_MAX_H = 2.15
UNCLOSED_MIN_RING = 0.52
SIGN_MAX_WORDS = 8

_SIGN_RE = re.compile(
    r"\b(welcome\s+to|class\s*\d|room\s*\d|\d+\s*(st|nd|rd|th)\s*floor|no\s+entry|staff\s+only)\b"
    r"|cosp[l1i]ay\s+caf[eé]"
    r"|^\W*\d+\s*[-–]\s*\d+\W*$",
    re.I,
)

_TITLE_RE = re.compile(r"^\W*(chapter|chap|ch|episode|ep|vol(?:ume)?)\s*\.?\s*\d", re.I)
_NOTE_RE = re.compile(r"^\s*\*+\s*[A-Za-z]|\b(?:T/?N|SIGN|NOTE)\s*:", re.I)


last_dropped = []          # son detect() çağrısında atlanan balon dışı metinler (tanı için json'a yazılır)


def _drop(text, why):
    if text and any(c.isalpha() for c in text) and len(last_dropped) < 60:
        last_dropped.append(dict(src=text[:120], why=why))


def _real_words(text):
    return [w for w in re.findall(r"[A-Za-z][A-Za-z']*", text) if sum(c.isalpha() for c in w) >= 2]


def _is_sfx_like(text):
    words = _real_words(text)
    if not words:
        return True
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    all_caps = (sum(c.isupper() for c in letters) / len(letters)) >= 0.85
    if all_caps and len(words) <= 2:
        return True
    return False


def _looks_like_sign(text):
    if _NOTE_RE.search(text):
        return False
    return len(text.split()) <= SIGN_MAX_WORDS and bool(_SIGN_RE.search(text))


def _is_rectangular_bubble(poly):
    pts = np.asarray(poly, dtype=np.float32)
    if len(pts) < 4:
        return False
    _, _, w, h = cv2.boundingRect(pts)
    if w <= 0 or h <= 0:
        return False
    area = cv2.contourArea(pts)
    return (area / float(w * h)) >= 0.88


def _is_color_page(rgb):
    s = 600.0 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    return float(((sat > 75) & (val > 40)).mean()) > COLOR_SAT_RATIO


def _components(gray):
    _, l_lab, l_st, _ = cv2.connectedComponentsWithStats((gray > LIGHT_T).astype(np.uint8), connectivity=4)
    _, d_lab, d_st, _ = cv2.connectedComponentsWithStats((gray < DARK_T).astype(np.uint8), connectivity=4)
    return (l_lab, l_st), (d_lab, d_st)


def _is_narration_box(gray, comps, box):
    (l_lab, l_st), (d_lab, d_st) = comps
    H, W = gray.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return False

    sub = l_lab[y0:y1, x0:x1]
    ids, cnt = np.unique(sub[sub > 0], return_counts=True)
    if len(ids) > 0 and cnt.max() >= 0.78 * cnt.sum():
        k = ids[cnt.argmax()]
        cx, cy, cw, ch, _ = l_st[k]
        m = 4
        if (m < cx and m < cy and cx + cw < W - m and cy + ch < H - m
                and cw * ch <= 0.45 * W * H
                and cx <= x0 + m and cy <= y0 + m and cx + cw >= x1 - m and cy + ch >= y1 - m):
            comp = (l_lab[cy:cy + ch, cx:cx + cw] == k).astype(np.uint8)
            cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs and cv2.contourArea(max(cs, key=cv2.contourArea)) >= BOX_FILL * cw * ch:
                t = 4
                strips = [
                    gray[max(cy - t, 0):cy, cx:cx + cw].min(axis=0, initial=255),
                    gray[cy + ch:min(cy + ch + t, H), cx:cx + cw].min(axis=0, initial=255),
                    gray[cy:cy + ch, max(cx - t, 0):cx].min(axis=1, initial=255),
                    gray[cy:cy + ch, cx + cw:min(cx + cw + t, W)].min(axis=1, initial=255),
                ]
                if sum(float((s < 120).mean()) >= 0.55 for s in strips if s.size) >= 3:
                    return True

    dsub = d_lab[y0:y1, x0:x1]
    dids, dcnt = np.unique(dsub[dsub > 0], return_counts=True)
    if len(dids) > 0 and dcnt.max() >= 0.72 * dcnt.sum():
        k = dids[dcnt.argmax()]
        cx, cy, cw, ch, _ = d_st[k]
        m = 4
        if (m < cx and m < cy and cx + cw < W - m and cy + ch < H - m
                and 400 < cw * ch <= 0.40 * W * H
                and cx <= x0 + m and cy <= y0 + m and cx + cw >= x1 - m and cy + ch >= y1 - m):
            comp = (d_lab[cy:cy + ch, cx:cx + cw] == k).astype(np.uint8)
            cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs and cv2.contourArea(max(cs, key=cv2.contourArea)) >= BOX_FILL * cw * ch:
                return True

    return False


def _is_unclosed_bubble(gray, comps, box, text, num_lines, line_h, med_h):
    if _looks_like_sign(text) or _TITLE_RE.search(text) or _is_sfx_like(text):
        return False
    if len(_real_words(text)) < 3:
        return False
    if med_h > 0 and line_h > UNCLOSED_MAX_H * med_h:
        return False
    (l_lab, l_st), _ = comps
    H, W = gray.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = l_lab[y0:y1, x0:x1]
    ids, cnt = np.unique(sub[sub > 0], return_counts=True)
    if len(ids) == 0 or cnt.max() < 0.80 * cnt.sum():
        return False
    k = ids[cnt.argmax()]
    cx, cy, cw, ch, area = l_st[k]
    edge_touches = int(cx <= 3) + int(cy <= 3) + int(cx + cw >= W - 3) + int(cy + ch >= H - 3)
    if edge_touches >= 2:
        return False
    if area > 0.25 * W * H or area < 1.70 * (x1 - x0) * (y1 - y0):
        return False
    if float(area) / max(1, cw * ch) < 0.45:
        return False
    p = int(max(10, 0.50 * line_h))
    a0, b0, a1, b1 = max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W), min(y1 + p, H)
    ring = np.ones((b1 - b0, a1 - a0), bool)
    ring[y0 - b0:y1 - b0, x0 - a0:x1 - a0] = False
    ring_px = gray[b0:b1, a0:a1][ring]
    if ring_px.size == 0:
        return False
    return float((ring_px > LIGHT_T).mean()) >= UNCLOSED_MIN_RING


def _is_screentone_dialogue(gray, box, text, num_lines, line_h, med_h):
    if _looks_like_sign(text) or _TITLE_RE.search(text) or _is_sfx_like(text):
        return False
    if num_lines < 2 or len(_real_words(text)) < 4:
        return False
    if med_h > 0 and not (0.70 * med_h <= line_h <= 1.35 * med_h):
        return False
    H, W = gray.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return False
    p = int(max(10, 0.5 * line_h))
    a0, b0, a1, b1 = max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W), min(y1 + p, H)
    ring = np.ones((b1 - b0, a1 - a0), bool)
    ring[y0 - b0:y1 - b0, x0 - a0:x1 - a0] = False
    ring_px = gray[b0:b1, a0:a1][ring]
    if ring_px.size == 0:
        return False
    return float((ring_px > 165).mean()) >= 0.78


def _is_stylized_dialogue(text, line_h, med_h):
    if _looks_like_sign(text) or _TITLE_RE.search(text) or _is_sfx_like(text):
        return False
    if med_h <= 0 or not (STYLIZED_MIN_H * med_h <= line_h <= STYLIZED_MAX_H * med_h):
        return False
    words = {w.lower() for w in _real_words(text)}
    if len(words) < 3:
        return False
    return bool(re.search(r"[?!.,…]|\w'\w", text))


def _is_screen_text(text, confs):
    """Telefon ekranı, mesaj, not gibi balon dışındaki küçük harfli cümleler ("Meet you at the gate.",
    "exhibit at Hakata Station"). Ses efektleri ve vurgulu iç sesler hep büyük harf yazılır; karışık
    harfli, en az iki kelimelik, net okunan satırlar okunması gereken yazıdır."""
    if _looks_like_sign(text) or _TITLE_RE.search(text):
        return False
    words = _real_words(text)
    letters = [c for c in text if c.isalpha()]
    if len(words) < 2 or len(letters) < 8:
        return False
    if sum(c.islower() for c in letters) < 0.5 * len(letters):
        return False
    return bool(confs) and min(confs) >= 85


def _is_short_dialogue(text):
    """Balon dışındaki kısa replik/iç ses ("HE'S", "Whee!", "I remember him..."): kesme işaretli
    kısaltma ya da konuşma noktalaması taşır. Ses efekti olup olmadığına Gemini karar verir
    (bölge 'free' işaretlenir; efektse boş döner ve sayfaya dokunulmaz)."""
    if _looks_like_sign(text) or _TITLE_RE.search(text):
        return False
    words = _real_words(text)
    if not words:
        return False
    if re.search(r"[A-Za-z]'[A-Za-z]", text):
        return True
    st = text.strip()
    if len(words) == 1 and re.fullmatch(r"[A-Z][A-Z'-]{2,}\.", st):
        return True                                    # "WRONG.": tek kelime + tek nokta, ses efekti noktayla bitmez
    if len(words) == 1 and re.fullmatch(r"[A-Z]{3,}-", st):
        return True                                    # "CLOSE-": tireyle bölünmüş kelime başı
    if not re.search(r"(\.\.|…|[?!,])\W*$|^\W*(\.\.|…)", text.strip()):
        # "Sure.", "Too bad." gibi noktayla biten, küçük harfli kısa replikler. Ses efektleri büyük harf yazılır.
        letters = [c for c in text if c.isalpha()]
        if not (text.strip().endswith(".") and len(letters) >= 3
                and sum(c.islower() for c in letters) >= 0.5 * len(letters)):
            return False
    if len(words) >= 2:
        return True
    w = words[0]
    # tek kelimelik ünlem: büyük harfli tek kelimeler genelde ses efektidir (BAM!, THUD!)
    return not w.isupper() and len(w) >= 3


def _is_trailing_word(text, line_h, med_h):
    """Tek büyük harfli kelime + üç nokta ("PERHAPS...", "STILL..."): sayfadaki normal yazı boyundaysa yarım
    kalan replik ya da iç sestir, çevrilir. Ses efektleri genelde iri çizilir ya da sesli harfsizdir ("HFF...").
    Bölge 'free' işaretlenir; yine de efektse Gemini boş döndürür ve sayfaya dokunulmaz."""
    st = text.strip()
    if not med_h or not re.fullmatch(r"[A-Z]{4,}(\.{2,}|…)", st):
        return False
    w = re.sub(r"[^A-Z]", "", st)
    if sum(c in "AEIOU" for c in w) < 2 or re.search(r"(.)\1\1", w):
        return False
    return 0.75 * med_h <= line_h <= 1.35 * med_h


def _is_bogus_bubble(poly):
    """Balon bulucu bazen yüz/saç gibi beyaz çizim alanlarını balon sanar (çok girintili, yüzlerce
    köşeli şekil). Gerçek balonlar (sivri 'şok' balonları dahil) daha düzgündür."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    n = len(pts)
    if n < 100:
        return False
    hull = cv2.contourArea(cv2.convexHull(pts))
    sol = cv2.contourArea(pts) / hull if hull > 0 else 0
    return n >= 300 or sol < 0.80


def _is_toned_area(gray, poly, ws):
    """Balon sanılan alanın içi (yazılar dışında) beyaz değil de tram/gri tonluysa True."""
    H, W = gray.shape
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((11, 11), np.uint8))
    for w in ws:
        m[int(w["y0"]):int(w["y1"]) + 1, int(w["x0"]):int(w["x1"]) + 1] = 0
    v = gray[m > 0]
    return v.size >= 500 and float((v < 235).mean()) >= 0.08


def _attach_leftovers(regs, leftovers, W, H, med_h=0, bubs=()):
    """Tek başına atlanan parçaları ("EVEN", "I", "SOME-") hemen bitişiğindeki yazıya ekler."""
    from . import bubbles
    for (x0, y0, x1, y1, text) in sorted(leftovers, key=lambda t: t[1]):
        lh = y1 - y0
        best, bgap = None, 1e9
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for r in regs:
            ry0, rx0, ry1, rx1 = r["box"][0] * H / 1000, r["box"][1] * W / 1000, r["box"][2] * H / 1000, r["box"][3] * W / 1000
            gap = max(ry0 - y1, y0 - ry1, 0)
            if r.get("bubble") is not None:
                if med_h and lh > 1.6 * med_h:           # iri efekt yazısı replike karışmasın
                    continue
                poly = np.array([[px * W / 1000, py * H / 1000] for px, py in r["bubble"]], np.float32)
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), True) < -1.2 * max(lh, 1):
                    continue
                if gap <= 2.5 * max(lh, 1) and gap < bgap:
                    best, bgap = r, gap
                continue
            tl = r.get("_lh") or 0
            if tl and (lh > 1.8 * tl or tl > 1.8 * lh):  # boyu çok farklı (büyük "Contents" başlığı): cümleye ait değil
                continue
            ov = min(x1, rx1) - max(x0, rx0)
            if ov < 0.3 * min(x1 - x0, rx1 - rx0):
                continue
            if gap <= 1.2 * max(lh, 1) and gap < bgap:
                best, bgap = r, gap
        if best is None:
            continue
        ry0_b, ry1_b = best["box"][0] * H / 1000, best["box"][2] * H / 1000
        before = (y0 + y1) / 2 < (ry0_b + ry1_b) / 2
        best["src"] = _join([text, best["src"]] if before else [best["src"], text])
        best["box"] = [min(best["box"][0], int(y0 / H * 1000)), min(best["box"][1], int(x0 / W * 1000)),
                       max(best["box"][2], int(y1 / H * 1000) + 1), max(best["box"][3], int(x1 / W * 1000) + 1)]
        if best.get("bubble") is not None:
            # İkiye bölünmüş dikenli balonda ("SOME-" üst parçada, "BODY HELP!" alt parçada) eklenen satırın
            # bulunduğu balon parçası da birleştirilir ki snap_regions ve silme üst satırı kesip hayalet bırakmasın.
            bm = bubbles.mask((H, W), best["bubble"])
            for b2 in bubs:
                if cv2.pointPolygonTest(b2["poly"].astype(np.int32), (float(cx), float(cy)), False) >= 0:
                    cv2.fillPoly(bm, [b2["poly"].astype(np.int32)], 1)
            bm[max(0, int(y0) - 4):min(H, int(y1) + 4), max(0, int(x0) - 4):min(W, int(x1) + 4)] = 1
            k_close = max(7, int(0.8 * lh)) | 1
            bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
            cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c_ = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
                best["bubble"] = bubbles.to_norm(c_, W, H)
        last_dropped[:] = [d for d in last_dropped if d["src"] != text[:120]]


def _is_plain_background_text(gray, comps, box, text):
    if _TITLE_RE.search(text) or _looks_like_sign(text) or _is_sfx_like(text):
        return False
    if len(_real_words(text)) < 3:
        return False
    (l_lab, l_st), _ = comps
    H, W = gray.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = l_lab[y0:y1, x0:x1]
    ids, cnt = np.unique(sub[sub > 0], return_counts=True)
    if len(ids) == 0 or cnt.max() < 0.8 * cnt.sum():
        return False
    k = ids[cnt.argmax()]
    cx, cy, cw, ch, area = l_st[k]
    m = 3
    page_like = cx <= m or cy <= m or cx + cw >= W - m or cy + ch >= H - m or area > 0.25 * W * H
    if not page_like:
        return False
    p = int(max(12, 0.8 * (y1 - y0)))
    a0, b0, a1, b1 = max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W), min(y1 + p, H)
    ring = np.ones((b1 - b0, a1 - a0), bool)
    ring[y0 - b0:y1 - b0, x0 - a0:x1 - a0] = False
    return float((gray[b0:b1, a0:a1][ring] > LIGHT_T).mean()) >= 0.96


def _is_vertical_bubble_text(gray, box, text, lines):
    """Uzun ince (dikenli) bir balona harf/kelime alt alta yazılmış bağırış: "GET / IT / UP".
    Balon bulucu dikenli ince balonu çoğu zaman bulamaz; yazının hemen çevresi beyazsa (balonun içi)
    efekt değil replik sayılır. Çizimin üstündeki ses efektlerinin çevresi beyaz olmaz."""
    if _TITLE_RE.search(text):
        return False
    toks = [t for t in re.split(r"\s+", text) if any(c.isalpha() for c in t)]
    if not toks:
        return False
    H, W = gray.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh < 2.0 * bw:
        return False
    if len(lines) >= 3:                                # kelimeler ayrı satır okunmuş: "GET / IT / UP"
        if len(toks) < 2 or max(len(t) for t in toks) > 5:
            return False
    elif bh < 2.2 * bw or sum(len(t) for t in toks) > 14:   # RapidOCR dikey yazıyı tek satır okumuş: "ITUP"
        return False
    # Kutunun içinde yazıyı saran tek parça beyaz alan (balonun içi) olmalı: kutu boyunun çoğunu kaplayan,
    # alanın büyük kısmını tutan bir açık renkli bölge. Çizim üstündeki efektte zemin parça parçadır.
    light = (gray[y0:y1, x0:x1] > LIGHT_T).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    if n <= 1:
        return False
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_HEIGHT] < 0.8 * bh or st[k, cv2.CC_STAT_AREA] < 0.25 * bw * bh:
        return False
    if st[k, cv2.CC_STAT_AREA] >= 0.4 * bw * bh:
        return True
    # kalın harfler beyaz alanı parçalayabilir: kutunun sağ/sol kenarına değmeyen koyu parçalar (balonun
    # içindeki harfler) beyaz alana katılıp yeniden bakılır
    dark = 1 - light
    nd, labd, std, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    full = light.copy()
    for j in range(1, nd):
        if std[j, cv2.CC_STAT_LEFT] > 0 and std[j, cv2.CC_STAT_LEFT] + std[j, cv2.CC_STAT_WIDTH] < bw:
            full[labd == j] = 1
    n2, _, st2, _ = cv2.connectedComponentsWithStats(full, connectivity=4)
    if n2 <= 1:
        return False
    k2 = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
    return st2[k2, cv2.CC_STAT_AREA] >= 0.45 * bw * bh and st2[k2, cv2.CC_STAT_HEIGHT] >= 0.8 * bh


def _vertical_bubble_poly(gray, box, W, H):
    """Dikey balon yazısını saran beyaz alanın (balonun içi, harfler dahil) çokgeni; normalize (0-1000)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    bw = max(1, x1 - x0)
    p = int(0.3 * bw)
    a0, b0, a1, b1 = max(x0 - p, 0), max(y0 - p // 2, 0), min(x1 + p, W), min(y1 + p // 2, H)
    light = (gray[b0:b1, a0:a1] > LIGHT_T).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab == k).astype(np.uint8)
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2) + np.array([a0, b0])
    if len(c) < 3:
        return None
    return [[int(round(px * 1000 / W)), int(round(py * 1000 / H))] for px, py in c]


def _read_vertical_text(rgb, poly_norm, W, H):
    """Dikey balondaki harfleri (yukarıdan aşağı) yan yana dizip RapidOCR'a yatay satır olarak okutur.
    RapidOCR alt alta harfleri ya hiç ya da eksik okur ("GET IT UP" yerine "ITUP"). Kelime araları
    harfler arasındaki büyük boşluklardan bulunur. Okunamazsa None."""
    from . import models
    if not poly_norm:
        return None
    m = np.zeros((H, W), np.uint8)
    pts = np.array([[x * W / 1000, y * H / 1000] for x, y in poly_norm], np.int32)
    cv2.fillPoly(m, [pts], 1)
    m = cv2.erode(m, np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 128) & (m > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comps = [st[i] for i in range(1, n) if st[i][4] >= 30]
    if len(comps) < 2:
        return None
    big_h = max(c[3] for c in comps)
    comps = [c for c in comps if c[3] >= 0.08 * big_h or c[4] >= 0.02 * big_h * big_h]
    comps.sort(key=lambda c: c[1])
    # dikeyde örtüşen parçalar aynı harftir ("!" noktası, "İ" noktası)
    letters = []
    for x, y, w, h, a in comps:
        lh_ = letters[-1][3] - letters[-1][1] if letters else 0
        small = letters and (h < 0.45 * lh_ or lh_ < 0.45 * h)    # nokta/ünlem parçası
        if letters and (y < letters[-1][3] - 0.3 * min(h, lh_) or (small and y < letters[-1][3] + 0.25 * max(h, lh_))):
            L = letters[-1]
            letters[-1] = [min(L[0], x), min(L[1], y), max(L[2], x + w), max(L[3], y + h)]
        else:
            letters.append([x, y, x + w, y + h])
    if not 2 <= len(letters) <= 20:
        return None
    hs = sorted(L[3] - L[1] for L in letters)
    mh = hs[len(hs) // 2]
    gaps = [letters[i + 1][1] - letters[i][3] for i in range(len(letters) - 1)]
    gmed = sorted(gaps)[len(gaps) // 2] if gaps else 0
    th = max(gmed * 2.2, 0.45 * mh)
    target = 48
    sc = target / max(1, mh)
    pieces, sp = [], int(target * 0.6)
    for i, (x0, y0, x1, y1) in enumerate(letters):
        crop = 255 - ink[y0:y1, x0:x1] * 255
        nh = max(4, int((y1 - y0) * sc)); nw = max(2, int((x1 - x0) * sc))
        pieces.append(cv2.resize(crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA))
        if i < len(gaps) and gaps[i] > th:
            pieces.append(None)                         # kelime arası
    hh = max(p.shape[0] for p in pieces if p is not None) + 16
    cols = []
    for p in pieces:
        if p is None:
            cols.append(np.full((hh, sp), 255, np.uint8)); continue
        c = np.full((hh, p.shape[1] + 8), 255, np.uint8)
        top = hh - 8 - p.shape[0] if p.shape[0] < 0.6 * target else (hh - p.shape[0]) // 2
        c[top:top + p.shape[0], 4:4 + p.shape[1]] = p
        cols.append(c)
    strip = np.hstack([np.full((hh, 12), 255, np.uint8)] + cols + [np.full((hh, 12), 255, np.uint8)])
    t = models.rapid_rec(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB))
    t = " ".join(str(t or "").split())
    return t if sum(c.isalpha() for c in t) >= 2 else None


class OCRError(Exception):
    pass


def _setup(path=""):
    try:
        import pytesseract
    except ImportError:
        raise OCRError("pytesseract kurulu değil (pip install pytesseract).")
    cands = [path, shutil.which("tesseract")] + WIN_PATHS
    for c in cands:
        if c and os.path.exists(c):
            pytesseract.pytesseract.tesseract_cmd = c
            return pytesseract
    raise OCRError("Tesseract bulunamadı.")


def _run(pt, g, scale, conf_min=45):
    d = pt.image_to_data(g, lang="eng", config="--oem 1 --psm 11", output_type=pt.Output.DICT)
    out = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except Exception:
            conf = -1
        if not t or conf < conf_min or not any(c.isalnum() for c in t):
            continue
        x, y, w, h = (d["left"][i] / scale, d["top"][i] / scale, d["width"][i] / scale, d["height"][i] / scale)
        if h < 6:
            continue
        out.append(dict(t=t, x0=x, y0=y, x1=x + w, y1=y + h, conf=conf))
    return out


def _iou(a, b):
    ix = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    iy = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    if ix <= 0 or iy <= 0:
        return 0
    inter = ix * iy
    return inter / ((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) - inter)


def _words(img, path):
    pt = _setup(path)
    g = img.convert("L")
    scale = 1.0
    if max(g.size) < 2600:
        scale = 2.0 if max(g.size) < 1800 else 1.5
        g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
    try:
        words = _run(pt, g, scale)
        inv = _run(pt, Image.fromarray(255 - np.asarray(g)), scale, conf_min=60)
    except Exception as e:
        raise OCRError(f"Tesseract çalışmadı: {e}")
    for w in inv:
        clash = [o for o in words if _iou(w, o) > 0.2]
        if not clash:
            words.append(w)
        elif all(w["conf"] > o["conf"] + 15 for o in clash):
            words = [o for o in words if o not in clash] + [w]
    return words


def _lines(words):
    words = sorted(words, key=lambda w: (w["y0"] + w["y1"]) / 2)
    lines = []
    for w in words:
        h = w["y1"] - w["y0"]
        cy = (w["y0"] + w["y1"]) / 2
        for ln in lines:
            lh = ln["y1"] - ln["y0"]
            h_min, h_max = min(h, lh), max(h, lh)
            # Dikey bağırış kutusu (ör. 400 px yüksekliğinde "TAKAKURA!") yatay satırlarla aynı satır sayılmaz;
            # yatay boşluk sınırı da büyük olanla değil h_min ile ölçülür ki sayfanın karşısındaki balona atlamasın.
            same_row = h_min >= 0.45 * h_max and abs(cy - (ln["y0"] + ln["y1"]) / 2) < 0.5 * h_min
            gap = max(w["x0"], ln["x0"]) - min(w["x1"], ln["x1"])
            if same_row and -0.3 * h_min < gap < 1.5 * h_min:
                ln["ws"].append(w)
                ln["x0"], ln["y0"] = min(ln["x0"], w["x0"]), min(ln["y0"], w["y0"])
                ln["x1"], ln["y1"] = max(ln["x1"], w["x1"]), max(ln["y1"], w["y1"])
                break
        else:
            lines.append(dict(ws=[w], x0=w["x0"], y0=w["y0"], x1=w["x1"], y1=w["y1"]))
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
                h_min, h_max = min(ha, hb), max(ha, hb)
                row = h_min >= 0.45 * h_max and abs((a["y0"] + a["y1"]) / 2 - (b["y0"] + b["y1"]) / 2) < 0.5 * h_min
                gap = max(a["x0"], b["x0"]) - min(a["x1"], b["x1"])
                if row and -0.3 * h_min < gap < 1.5 * h_min:
                    a["ws"] += b["ws"]
                    a["x0"], a["y0"] = min(a["x0"], b["x0"]), min(a["y0"], b["y0"])
                    a["x1"], a["y1"] = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
                    del lines[j]
                    changed = True
                    break
            if changed:
                break
    for ln in lines:
        ln["text"] = " ".join(w["t"] for w in sorted(ln["ws"], key=lambda w: w["x0"]))
    return lines


def _case_clash(a, b):
    """Biri tamamen büyük harfli tek kelime (efekt: "SQUIRM"), öteki küçük harfli cümleyse aynı yazıya ait değildir."""
    def style(t):
        lt = [c for c in t if c.isalpha()]
        if len(lt) < 4:
            return None
        low = sum(c.islower() for c in lt) / len(lt)
        if low >= 0.5 and len(t.split()) >= 2 and len(lt) >= 8:   # gerçek küçük harfli cümle (OCR'ın "That?" hatası değil)
            return "lower"
        if low == 0 and len(t.split()) == 1:
            return "caps-word"
        return None
    sa, sb = style(a.get("text", "")), style(b.get("text", ""))
    return {sa, sb} == {"lower", "caps-word"}


def _group(lines):
    n = len(lines)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            a, b = lines[i], lines[j]
            lh = min(a["y1"] - a["y0"], b["y1"] - b["y0"])
            gap = max(a["y0"], b["y0"]) - min(a["y1"], b["y1"])
            ox = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            wmin = min(a["x1"] - a["x0"], b["x1"] - b["x0"])
            if (gap < 0.9 * lh and ox > 0.25 * wmin and 0.6 < (a["y1"] - a["y0"]) / (b["y1"] - b["y0"]) < 1.7
                    and not _case_clash(a, b)):
                par[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(lines[i])
    return list(groups.values())


def _join(lines):
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].isalpha():
            out = out[:-1] + ln
        else:
            out = (out + " " + ln).strip()
    return out


def _bubble_text(pt, rgb, b):
    x, y, w, h = b["bbox"]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(b["poly"] - [x, y]).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((5, 5), np.uint8))
    g = cv2.cvtColor(rgb[y:y + h, x:x + w], cv2.COLOR_RGB2GRAY)
    g = np.where(m > 0, g, 255).astype(np.uint8)
    sc = 2.0 if max(w, h) < 600 else 1.0
    im = Image.fromarray(g)
    if sc != 1.0:
        im = im.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
    im = Image.fromarray(np.pad(np.asarray(im), 20, constant_values=255))
    d = pt.image_to_data(im, lang="eng", config="--oem 1 --psm 6", output_type=pt.Output.DICT)
    rows, box = {}, None
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except Exception:
            conf = -1
        if not t or conf < 20 or not any(c.isalnum() or c in "!?" for c in t):
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        rows.setdefault(key, []).append((d["left"][i], t))
        bx0, by0 = (d["left"][i] - 20) / sc + x, (d["top"][i] - 20) / sc + y
        bx1, by1 = bx0 + d["width"][i] / sc, by0 + d["height"][i] / sc
        box = (bx0, by0, bx1, by1) if box is None else (min(box[0], bx0), min(box[1], by0), max(box[2], bx1), max(box[3], by1))
    text = _join(" ".join(t for _, t in sorted(ws)) for _, ws in sorted(rows.items()))
    if sum(c.isalpha() for c in text) < 2 or box is None:
        return None
    return text, box


def engine_name(engine="auto"):
    from . import models
    if engine in ("auto", "rapid") and models.rapid():
        return "rapid"
    if engine == "rapid":
        raise OCRError("RapidOCR yüklenemedi: " + models.rapid_status())
    return "tesseract"


def _extend_poly(poly, rects, shape, tol):
    H, W = shape
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    for x0, y0, x1, y1 in rects:
        m[max(0, int(y0) - 3):int(y1) + 3, max(0, int(x0) - 3):int(x1) + 3] = 1
    k = int(2 * tol + 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.asarray(poly)
    return cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.2, True).reshape(-1, 2)


def _split_sfx(words, page_med, gray=None):
    if not words:
        return words, [], []
    if page_med <= 0:
        page_med = statistics.median(w["y1"] - w["y0"] for w in words) or 1
    big = [w for w in words if (w["y1"] - w["y0"]) > SFX_H * page_med
           and not re.search(r"[!?]|[A-Za-z]['’][A-Za-z]", w["t"])]
    if not big:
        return words, [], []
    ids = {id(w) for w in big}
    normal = [w for w in words if id(w) not in ids]
    stylized, rejected = [], []
    for g in _group(_lines([dict(w) for w in big])):
        g = sorted(g, key=lambda l: l["y0"])
        text = " ".join(l["text"] for l in g).strip()
        lh = statistics.median(l["y1"] - l["y0"] for l in g)
        letters = [c for c in text if c.isalpha()]
        heading = (len(letters) >= 6 and sum(c.islower() for c in letters) >= 0.5 * len(letters)
                   and not _is_sfx_like(text))          # "Contents" gibi büyük başlık (efektler büyük harf olur)
        bx = (min(l["x0"] for l in g), min(l["y0"] for l in g), max(l["x1"] for l in g), max(l["y1"] for l in g))
        if KEEP_STYLIZED_DIALOGUE and (heading or _is_stylized_dialogue(text, lh, page_med) or _is_short_dialogue(text)):
            stylized.append(g)
        elif gray is not None and _is_vertical_bubble_text(gray, bx, text, g):
            g[0]["_vertical"] = True                     # dikenli ince balondaki dikey bağırış ("GET IT UP")
            stylized.append(g)
        else:
            _drop(text, "büyük-yazı/efekt")
            rejected.append((min(l["x0"] for l in g), min(l["y0"] for l in g),
                             max(l["x1"] for l in g), max(l["y1"] for l in g), text))
    return normal, stylized, rejected


def _bubble_groups(lns):
    n = len(lns)
    if n < 2:
        return [lns] if lns else []
    mh = statistics.median(l["y1"] - l["y0"] for l in lns) or 1
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            a, b = lns[i], lns[j]
            vgap = max(a["y0"], b["y0"]) - min(a["y1"], b["y1"])
            hgap = max(a["x0"], b["x0"]) - min(a["x1"], b["x1"])
            if ((vgap <= 1.0 * mh and hgap < 0) or (vgap < -0.4 * mh and hgap <= 0.8 * mh)) and not _case_clash(a, b):
                par[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(lns[i])
    return list(groups.values())


def _row_sort(lines):
    if not lines:
        return lines
    mh = statistics.median(l["y1"] - l["y0"] for l in lines) or 1
    return sorted(lines, key=lambda l: (round(((l["y0"] + l["y1"]) / 2) / (0.6 * mh)), l["x0"]))


def _split_columns(lines):
    """Bitişik çizilmiş iki balon tek balon gibi bulunduğunda yazılar yan yana iki sütun olur. Hiçbir satırın
    kesmediği dikey bir boşluk varsa ve her iki yanda en az 2 satır kalıyorsa sütunlara ayırır.
    Tek bir balonun ortalanmış satırları hep üst üste bindiği için böyle bir boşluk oluşmaz."""
    if len(lines) < 4:
        return [lines]
    spans = sorted((l["x0"], l["x1"]) for l in lines)
    best, reach = None, spans[0][1]
    for x0, x1 in spans[1:]:
        if x0 > reach:                                  # bu x aralığından hiçbir satır geçmiyor
            cut = (reach + x0) / 2
            left = [l for l in lines if l["x1"] <= cut]
            right = [l for l in lines if l["x0"] >= cut]
            if len(left) >= 2 and len(right) >= 2 and (best is None or x0 - reach > best[0]):
                best = (x0 - reach, left, right)
        reach = max(reach, x1)
    if best is None:
        return [lines]
    return _split_columns(best[1]) + _split_columns(best[2])


def _reading_order(lines, rtl=True):
    """Satırları okuma sırasına dizer: önce sütunlar (manga için sağdaki önce; biri tamamen öbürünün
    üstündeyse üstteki önce), sonra her sütunun içi yukarıdan aşağı."""
    cols = _split_columns(lines)
    if len(cols) == 1:
        return _row_sort(lines)

    def key(c):
        x = sum((l["x0"] + l["x1"]) / 2 for l in c) / len(c)
        return -x if rtl else x
    cols.sort(key=key)
    ordered = [cols[0]]
    for c in cols[1:]:                                   # dikeyde hiç örtüşmüyorsa üstteki önce okunur
        top = min(l["y0"] for l in c)
        pos = len(ordered)
        for k, o in enumerate(ordered):
            if max(l["y1"] for l in c) <= min(l["y0"] for l in o) and top < min(l["y0"] for l in o):
                pos = k
                break
        ordered.insert(pos, c)
    return [l for c in ordered for l in _row_sort(c)]


def _is_bare_title(text):
    """Yalnızca "Chapter 10" gibi çıplak bölüm numarası (çevrilmez). Arkasında başlık varsa çevrilir."""
    if not _TITLE_RE.search(text):
        return False
    rest = re.sub(r"^\W*(chapter|chap|ch|episode|ep|vol(?:ume)?)\s*\.?\s*[\d.]+\W*", "", text, flags=re.I)
    return len(_real_words(rest)) < 2


def _merge_two(a, b):
    first, second = sorted((a, b), key=lambda r: (r["box"][0], r["box"][1]))
    out = dict(a if (a.get("bubble") is not None or len(a.get("src", "")) >= len(b.get("src", ""))) else b)
    out["src"] = _join([first.get("src", ""), second.get("src", "")])
    out["box"] = [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                  max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]
    out["bubble"] = a.get("bubble") if a.get("bubble") is not None else b.get("bubble")
    out["caps"] = bool(a.get("caps")) and bool(b.get("caps"))
    out["free"] = bool(a.get("free")) and bool(b.get("free"))
    return out


def _box_overlap_x(a, b):
    return min(a[3], b[3]) - max(a[1], b[1])


def merge_hyphen_splits(regs, with_tr=False):
    """Kelimesi satır sonunda tireyle bölünmüş ve iki ayrı bölge olarak okunmuş yazıyı ("SOME-" + "BODY HELP!")
    tek bölgede birleştirir. with_tr=True: çevrilmiş bölgelerde çeviriler de birleştirilir ("Biri-" + "-si yardım
    etsin!" -> "Birisi yardım etsin!"). Liste yerinde değiştirilir; birleşen sayısı döner."""
    n_merged = 0
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(regs):
            at = str(a.get("src", "")).strip()
            if a.get("skip") or a.get("credit") or not re.search(r"[A-Za-z]-$", at):
                continue
            ay0, ax0, ay1, ax1 = a["box"]
            ah, aw = max(1, ay1 - ay0), max(1, ax1 - ax0)
            best = None
            for j, b in enumerate(regs):
                if i == j or b.get("skip") or b.get("credit"):
                    continue
                bt = str(b.get("src", "")).strip()
                if not bt[:1].isalpha():
                    continue
                by0, bx0, by1, bx1 = b["box"]
                bw = max(1, bx1 - bx0)
                vgap = by0 - ay1
                if not (-0.4 * ah <= vgap <= 1.2 * ah):
                    continue
                if _box_overlap_x(a["box"], b["box"]) < 0.5 * min(aw, bw):
                    continue
                if a.get("bubble") is not None and b.get("bubble") is not None and a["bubble"] != b["bubble"]:
                    continue
                if best is None or vgap < best[1]:
                    best = (j, vgap)
            if best is None:
                continue
            j = best[0]
            b = regs[j]
            m = _merge_two(a, b)
            m["src"] = at[:-1] + str(b.get("src", "")).strip()
            if "clean_box" in a or "clean_box" in b:
                ca, cb = a.get("clean_box") or a["box"], b.get("clean_box") or b["box"]
                m["clean_box"] = [min(ca[0], cb[0]), min(ca[1], cb[1]), max(ca[2], cb[2]), max(ca[3], cb[3])]
            m.pop("meas", None)
            if with_tr:
                # çizimde: balon sonradan bulunursa ve parça balonun dışında kalırsa o parça ayrıca silinir
                m["parts"] = [list(x) for x in (a.get("parts") or [a["box"]]) + (b.get("parts") or [b["box"]])]
                ta, tb = str(a.get("tr", "")).strip(), str(b.get("tr", "")).strip()
                if ta.endswith("-") and tb:
                    m["tr"] = ta[:-1] + (tb[1:] if tb.startswith("-") else tb)
                elif ta and tb:
                    m["tr"] = ta + " " + (tb[1:] if tb.startswith("-") else tb)
                else:
                    m["tr"] = (ta or tb).strip("-").strip()
            regs[min(i, j)] = m
            del regs[max(i, j)]
            n_merged += 1
            changed = True
            break
    return n_merged


def is_ocr_junk(r, regs):
    """Balon dışında, birkaç harflik ve sayfadaki diğer yazılar BÜYÜK harfken küçük harfle okunmuş parça
    (ör. uzaktaki minik bir figürün "Oot" diye okunması): çizimin bir parçasıdır, silinip çevrilmez."""
    if r.get("bubble") is not None or r.get("vbubble") or r.get("credit"):
        return False
    src = str(r.get("src", "")).strip()
    letters = [c for c in src if c.isalpha()]
    if not 1 <= len(letters) <= 3:
        return False
    if all(c.isupper() for c in letters):
        return False                                  # tamamı büyük harf: gerçek kısa ünlem olabilir ("OH!")
    others = [x for x in regs if x is not r and sum(c.isalpha() for c in str(x.get("src", ""))) >= 3]
    if len(others) < 2:
        return False
    caps_share = sum(1 for x in others if x.get("caps")) / len(others)
    y0, x0, y1, x1 = r["box"]
    small = (y1 - y0) <= 30 and (x1 - x0) <= 40       # binde: sayfanın ~%3'ünden küçük
    return caps_share >= 0.7 and small


def _dedup_regions(regs):
    """Aynı balondaki ya da üst üste binen metinleri TEK bölgede birleştirir.
    (Eskiden biri atılıyordu: atılan yazı silinmeden kalıyor, aynı balona iki metin üst üste çiziliyordu.)"""
    regs = list(regs)
    changed = True
    while changed and len(regs) > 1:
        changed = False
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                a, b = regs[i], regs[j]
                ba, bb = a.get("bubble"), b.get("bubble")
                if ba is not None and bb is not None:
                    hit = ba == bb                      # aynı balon
                else:
                    ay0, ax0, ay1, ax1 = a["box"]
                    by0, bx0, by1, bx1 = b["box"]
                    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
                    small = max(1, min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)))
                    acx, acy, bcx, bcy = (ax0 + ax1) / 2, (ay0 + ay1) / 2, (bx0 + bx1) / 2, (by0 + by1) / 2
                    hit = (inter / small > 0.35 or (ax0 <= bcx <= ax1 and ay0 <= bcy <= ay1)
                           or (bx0 <= acx <= bx1 and by0 <= acy <= by1))
                if hit:
                    regs[i] = _merge_two(a, b)
                    del regs[j]
                    changed = True
                    break
            if changed:
                break
    return regs


def is_skipped_color_page(img):
    """Renkli sayfalar şimdilik çevrilmez (SKIP_COLOR_PAGES)."""
    return SKIP_COLOR_PAGES and _is_color_page(np.asarray(img.convert("RGB")))


def _split_double(poly, g, shape):
    """İkili (birleşik) balon: balon birbirine bağlı iki-üç parçadan oluşuyorsa satırlar parçalarına göre
    ayrılır; her parça ayrı replik olarak çevrilir ve kendi parçasına yazılır. Dönüş: [(satırlar, parça
    poligonu)] ya da None (tek balon)."""
    from . import typeset
    if len(g) < 2:
        return None
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    lobes = typeset.split_lobes(m, [(l["x0"], l["y0"], l["x1"], l["y1"]) for l in g])
    if not lobes:
        return None
    parts = [[] for _ in lobes]
    for l in g:
        x0, y0, x1, y1 = (int(round(v)) for v in (l["x0"], l["y0"], l["x1"], l["y1"]))
        ov = [int(L[max(0, y0):y1 + 1, max(0, x0):x1 + 1].sum()) for L, _, _ in lobes]
        if max(ov) > 0:
            parts[int(np.argmax(ov))].append(l)
    out = []
    for (L, _, _), ls in zip(lobes, parts):
        if not ls or sum(c.isalpha() for l in ls for c in l["text"]) < 2:
            continue
        cnts, _ = cv2.findContours(L, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        out.append((ls, cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2)))
    if len(out) < 2 or sum(len(ls) for ls, _ in out) < len(g):
        return None                                    # yazısı tek parçada ya da bir satır dışarıda kalmış
    return out


def _split_joined_columns(poly, groups, gray, rtl=True):
    """Dış konturu düz olduğu için split_lobes'un tek parça sandığı yan yana bitişik balonları (aralarında
    iç bölme çizgisi ya da açık sütun boşluğu bulunan ikili balonlar: S.1 ve S.14) sütunlarına ayırır."""
    all_lns = [l for g in groups for l in g]
    cand = groups
    if len(cand) < 2:
        cols = _split_columns(all_lns)
        if len(cols) >= 2:
            cand = cols
    if len(cand) < 2:
        return None
    H, W = gray.shape
    pts = np.asarray(poly, np.int32)
    bx, by, bw, bh = cv2.boundingRect(pts)
    if bw < 24 or bh < 20:
        return None
    bm = np.zeros((bh, bw), np.uint8)
    cv2.fillPoly(bm, [pts - [bx, by]], 1)
    line_u = np.zeros((bh, bw), bool)
    for l in all_lns:
        lx0 = max(0, int(l["x0"]) - bx - 3); ly0 = max(0, int(l["y0"]) - by - 3)
        lx1 = min(bw, int(np.ceil(l["x1"])) - bx + 3); ly1 = min(bh, int(np.ceil(l["y1"])) - by + 3)
        line_u[ly0:ly1, lx0:lx1] = True
    wall = ((gray[by:by + bh, bx:bx + bw] <= 185) & ~line_u).astype(np.uint8)
    wall = cv2.dilate(wall, np.ones((3, 3), np.uint8))
    free_bm = (bm > 0) & (wall == 0)
    dts = []
    g_masks = []
    for g in cand:
        seed = np.ones((bh, bw), np.uint8)
        gm = np.zeros((bh, bw), bool)
        for l in g:
            lx0 = max(0, int(l["x0"]) - bx); ly0 = max(0, int(l["y0"]) - by)
            lx1 = min(bw, int(np.ceil(l["x1"])) - bx); ly1 = min(bh, int(np.ceil(l["y1"])) - by)
            seed[ly0:ly1, lx0:lx1] = 0
            gm[ly0:ly1, lx0:lx1] = True
        dts.append(cv2.distanceTransform(seed, cv2.DIST_L2, 3))
        g_masks.append(gm)
    own_idx = np.argmin(np.stack(dts, axis=0), axis=0)
    raw_out = []
    for gi, (g, gm) in enumerate(zip(cand, g_masks)):
        part = (((own_idx == gi) & free_bm) | (gm & (bm > 0))).astype(np.uint8)
        part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & bm
        n, lab, st, _ = cv2.connectedComponentsWithStats(part, connectivity=4)
        if n <= 1:
            return None
        ov = np.bincount(lab[gm & (part > 0)].ravel(), minlength=n)
        ov[0] = 0
        if ov.max() == 0:
            return None
        keep_ids = [k for k in range(1, n) if ov[k] > 0]
        comp = np.isin(lab, keep_ids).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, [c], -1, 1, -1)
        if filled[gm].mean() < 0.65:
            return None
        # Başka sütunun satır merkezini yutmamalı
        for oj, og in enumerate(cand):
            if oj == gi:
                continue
            for ol in og:
                ocx, ocy = int((ol["x0"] + ol["x1"]) / 2) - bx, int((ol["y0"] + ol["y1"]) / 2) - by
                if 0 <= ocy < bh and 0 <= ocx < bw and filled[ocy, ocx]:
                    return None
        poly_i = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2) + [bx, by]
        ys, xs = np.nonzero(filled)
        raw_out.append((g, poly_i, float(ys.mean()), float(xs.mean()), float(ys.max() - ys.min())))
    hmax = max(item[4] for item in raw_out)
    raw_out.sort(key=lambda it: (round(it[2] / max(1.0, 0.35 * hmax)), -it[3] if rtl else it[3]))
    return [(it[0], it[1]) for it in raw_out]


def _join_rescued(regs, W, H):
    """Yazı bulucuyla kurtarılan tek yazı alanı (dikey dizilmiş dikenli balon) balon bulucunun bulduğu
    parçalara bölünmüş olabilir: alanın içindeki bölgeler tek replik olur, balonu da o alan sayılır."""
    from . import models, bubbles
    for x0, y0, x1, y1 in list(getattr(models, "last_rescue", [])):
        inn = [r for r in regs if x0 <= (r["box"][1] + r["box"][3]) * W / 2000 <= x1
               and y0 <= (r["box"][0] + r["box"][2]) * H / 2000 <= y1]
        if not inn:
            continue
        inn.sort(key=lambda r: r["box"][0])
        m = inn[0]
        for r in inn[1:]:
            m = _merge_two(m, r)
        p = 3
        poly = np.array([[x0 - p, y0 - p], [x1 + p, y0 - p], [x1 + p, y1 + p], [x0 - p, y1 + p]], np.float32)
        # Balon bulucunun bulduğu parçalar (harfler iki kenara değince balonun içi parçalanır) birleştirilir:
        # balonun gerçek içi olur, kenar dikenleri silinmez.
        bm = np.zeros((H, W), np.uint8)
        for r in inn:
            if r.get("bubble"):
                bm |= bubbles.mask((H, W), r["bubble"])
        if bm.any():
            bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((int(0.6 * (y1 - y0) / max(1, len(inn))) | 1, 9), np.uint8))
            cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            if bx <= x0 + 2 * p and by <= y0 + 2 * p and bx + bw >= x1 - 2 * p and by + bh >= y1 - 2 * p:
                poly = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).astype(np.float32)
        m["bubble"] = bubbles.to_norm(poly, W, H)
        m.pop("free", None)
        m.pop("link", None)
        m["rescued"] = True
        regs = [r for r in regs if not any(r is q for q in inn)] + [m]
    return regs


TEXT_DET = False      # pipeline: yazı bulucu model açıkken True (kaçan yazılar onunla aranır)


def detect(img, tesseract_path="", rtl=True, engine="auto"):
    from . import bubbles
    W, H = img.size
    last_dropped.clear()
    rgb = np.asarray(img.convert("RGB"))
    if SKIP_COLOR_PAGES and _is_color_page(rgb):
        return []

    eng = engine_name(engine)

    gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    comps = _components(gray_full) if ONLY_NARRATION_OUTSIDE_BUBBLES else None
    regs, taken, leftovers = [], [], []
    credit_words = []           # künye satırları: aşağıdaki süzgeçlerde (balon dışı) atılsa da silinmek üzere eklenir
    if eng == "rapid":
        from . import models
        words = models.rapid_lines(rgb) or []
        if TEXT_DET:                                   # yazı bulucu açıksa RapidOCR'ın kaçırdığı yerler
            try:
                words += models.rescue_lines(rgb, words)
            except Exception:
                pass
        # Eğik yazılar (tabela, levha, afiş, ses efekti) çizimin parçasıdır: balon yazıları düz dizilir.
        # Bunlar çevrilmez ve silinmez; eğik bir tabelaya düz Türkçe yazı oturtmak çizimi bozar.
        # Telefon/ekran yazıları da eğik durabilir: küçük harfli ve normal boydaki satırlar korunur.
        kept = []
        all_med = statistics.median(w["y1"] - w["y0"] for w in words) if words else 0
        for w in words:
            lt = [c for c in w["t"] if c.isalpha()]
            screenish = ((not lt or (len(lt) >= 3 and sum(c.islower() for c in lt) >= 0.5 * len(lt)))
                         and (w["y1"] - w["y0"]) <= 2.0 * all_med)
            if abs(w.get("angle", 0.0)) >= TILT_SKIP_DEG and not screenish:
                _drop(w["t"], "eğik-yazı")
            elif sum(models._is_cjk(c) for c in w["t"]) > sum(c.isascii() and c.isalpha() for c in w["t"]):
                # İngilizce sayfadaki Japonca/Çince yazı (gazete, tabela, orijinal efekt) çizimin parçasıdır:
                # çevrilmez ve yakındaki İngilizce satırla (çevirmen notu) birleşip kutusunu büyütmez.
                _drop(w["t"], "asya-yazısı")
            else:
                kept.append(w)
        words = kept
        try:
            from . import credits
            credit_words = [w for w in words if credits.is_credit_text(w["t"])]
        except Exception:
            credit_words = []
        page_med = statistics.median(w["y1"] - w["y0"] for w in words) if words else 0
        rest = list(words)
        bubs = bubbles.find(rgb, boxes=[(w["x0"], w["y0"], w["x1"], w["y1"]) for w in words])
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        owner, orphan = {}, set()
        bogus = {bi for bi, b in enumerate(bubs) if _is_bogus_bubble(b["poly"])}
        polys = [b["poly"].astype(np.int32) for b in bubs]
        for w in words:
            c = (float((w["x0"] + w["x1"]) / 2), float((w["y0"] + w["y1"]) / 2))
            # İç içe bölgelerde (balonu çevreleyen açık renkli zemin de "balon" sanılabilir) en küçüğü seçilir.
            hits = [bi for bi, poly in enumerate(polys) if cv2.pointPolygonTest(poly, c, False) >= 0]
            if hits:
                owner[id(w)] = min(hits, key=lambda bi: bubs[bi]["area"])
        for w in words:
            if id(w) in owner:
                continue
            c = (float((w["x0"] + w["x1"]) / 2), float((w["y0"] + w["y1"]) / 2))
            tol = max(8.0, BUBBLE_TOL * (w["y1"] - w["y0"]))
            best, bd = None, -1e9
            for bi, poly in enumerate(polys):
                bx, by, bw, bh = bubs[bi]["bbox"]
                if not (bx - tol <= w["x0"] and w["x1"] <= bx + bw + tol and by - tol <= w["y0"] and w["y1"] <= by + bh + tol):
                    continue
                d = cv2.pointPolygonTest(poly, c, True)
                if d >= -tol and d > bd:
                    best, bd = bi, d
            if best is not None and any(owner.get(id(v)) == best for v in words if id(v) in owner):
                owner[id(w)] = best
                orphan.add(id(w))
        # Balonun içine düşen dev efekt yazısı (BA-BMP) balon metnine karışmasın: efekt ayrımına gitsin
        for bi in set(owner.values()):
            ws = [w for w in words if owner.get(id(w)) == bi]
            normal_h = [w["y1"] - w["y0"] for w in ws if (w["y1"] - w["y0"]) <= SFX_H * page_med]
            if not normal_h:
                # Hepsi iri yazı ve "balon" tramlı bir zemin ("EVEN THOUGH IT'S AUTUMN..." başlığı): bu bir
                # konuşma balonu değil, açık tonlu panel. Yazı serbest stilize metin olarak ele alınsın.
                if _is_toned_area(gray_full, bubs[bi]["poly"], ws):
                    for w in ws:
                        owner.pop(id(w), None)
                continue
            # Balonun kendi yazısı da iriyse ("SLOW-" / "POKE." gibi bağırarak söylenen replik) aynı boydaki
            # satırlar efekt sayılmaz; yalnızca balon yazısından belirgin biçimde büyük olanlar ayrılır.
            big_ref = max(SFX_H * page_med, 1.6 * max(normal_h))
            for w in ws:
                if (w["y1"] - w["y0"]) > big_ref and not re.search(r"[!?]|[A-Za-z]['’][A-Za-z]", w["t"]):
                    owner.pop(id(w), None)
        for bi, b in enumerate(bubs):
            poly = b["poly"].astype(np.int32)
            is_rect = _is_rectangular_bubble(poly)
            mine = [w for w in words if owner.get(id(w)) == bi]
            rest = [w for w in rest if w not in mine]
            if not mine:
                continue
            lns = [dict(ws=[w], text=w["t"], x0=w["x0"], y0=w["y0"], x1=w["x1"], y1=w["y1"]) for w in mine]
            groups = [g for g in _bubble_groups(lns) if sum(c.isalpha() for l in g for c in l["text"]) >= 2]
            if not groups:
                continue
            gboxes = [(min(l["x0"] for l in g), min(l["y0"] for l in g), max(l["x1"] for l in g), max(l["y1"] for l in g))
                      for g in groups]
            cells = [b["poly"]] if len(groups) == 1 else [None] * len(groups)
            fake = bi in bogus                    # çizim alanı: balon gibi davranma, yazıyı serbest metin say
            link = None
            if not fake:
                try:
                    sp = _split_double(b["poly"], [l for g in groups for l in g], (H, W))
                except Exception:
                    sp = None
                if sp is None:
                    try:
                        sp = _split_joined_columns(b["poly"], groups, gray_full, rtl=rtl)
                    except Exception:
                        sp = None
                if sp:
                    link = bi                          # aynı ikili balonun parçaları
                    groups, cells = [ls for ls, _ in sp], [pc for _, pc in sp]
                    gboxes = [(min(l["x0"] for l in g), min(l["y0"] for l in g), max(l["x1"] for l in g),
                               max(l["y1"] for l in g)) for g in groups]
            if fake:
                cells = [None] * len(groups)
                # Gerçek bir balon dışarıya geniş bir açıklıktan bağlandığı için bozuk görünmüş olabilir
                # (kenarına taşan "But..." yazısı): yazının çevresinde yerel olarak balon aranır.
                ng, ngb, ncell = [], [], []
                for g in groups:
                    try:
                        lp = bubbles.local_bubble(rgb, [(l["x0"], l["y0"], l["x1"], l["y1"]) for l in g])
                    except Exception:
                        lp = None
                    if lp is None:
                        ng.append(g); ngb.append(None); ncell.append(None)
                        continue
                    lpi = lp.astype(np.int32)
                    inn = [l for l in g if cv2.pointPolygonTest(
                        lpi, (float((l["x0"] + l["x1"]) / 2), float((l["y0"] + l["y1"]) / 2)), False) >= 0]
                    out = [l for l in g if l not in inn]
                    if inn:
                        ng.append(inn); ngb.append(lp); ncell.append(lp)
                    if out:
                        ng.append(out); ngb.append(None); ncell.append(None)
                groups = ng
                gboxes = [(min(l["x0"] for l in g), min(l["y0"] for l in g), max(l["x1"] for l in g), max(l["y1"] for l in g))
                          for g in groups]
                cells = ncell
            for g, (x0, y0, x1, y1), cell in zip(groups, gboxes, cells):
                real = cell is not None and fake          # yerel olarak bulunmuş gerçek balon
                orp = [l for l in g if id(l["ws"][0]) in orphan]
                if orp and cell is not None:
                    cell = _extend_poly(cell, [(l["x0"], l["y0"], l["x1"], l["y1"]) for l in orp], (H, W),
                                        max(8.0, BUBBLE_TOL * statistics.median(l["y1"] - l["y0"] for l in orp)))
                text = _join(l["text"] for l in _reading_order(g, rtl))
                letters = [c for c in text if c.isalpha()]
                if len(letters) < 2:
                    continue
                if is_rect and (_looks_like_sign(text) or _is_bare_title(text)):
                    continue
                if fake and (_looks_like_sign(text) or _TITLE_RE.search(text)):
                    continue
                regs.append(dict(
                    box=[int(y0 / H * 1000), int(x0 / W * 1000), int(y1 / H * 1000) + 1, int(x1 / W * 1000) + 1],
                    kind="speech", font="comic", slant=False, caps=sum(c.isupper() for c in letters) / len(letters) > 0.8,
                    color="black", src=text, tr="", skip=False, size_mul=1.0,
                    bubble=bubbles.to_norm(cell, W, H) if real else (
                        None if fake else bubbles.to_norm(cell if cell is not None else b["poly"], W, H)),
                    **({"free": True} if fake and not real else {}),
                    **({"link": link} if link is not None else {})))

        words, stylized, leftovers = _split_sfx(rest, page_med, gray_full)
        for g in stylized:
            x0, y0 = min(l["x0"] for l in g), min(l["y0"] for l in g)
            x1, y1 = max(l["x1"] for l in g), max(l["y1"] for l in g)
            text = _join(l["text"] for l in g)
            vb = _vertical_bubble_poly(gray_full, (x0, y0, x1, y1), W, H) if g[0].get("_vertical") else None
            if vb:
                try:
                    t2 = _read_vertical_text(rgb, vb, W, H)
                    if t2 and sum(c.isalpha() for c in t2) >= sum(c.isalpha() for c in text):
                        text = t2
                except Exception:
                    pass
            letters = [c for c in text if c.isalpha()]
            regs.append(dict(
                box=[int(y0 / H * 1000), int(x0 / W * 1000), int(y1 / H * 1000) + 1, int(x1 / W * 1000) + 1],
                kind="speech", font="comic", slant=False,
                caps=sum(c.isupper() for c in letters) / max(1, len(letters)) > 0.8,
                color="black", src=text, tr="", skip=False, size_mul=1.0, bubble=None, free=True,
                **({"vbubble": vb} if vb else {}),
                _lh=statistics.median(l["y1"] - l["y0"] for l in g)))
    else:
        pt = _setup(tesseract_path)
        for b in bubbles.find(rgb):
            try:
                res = _bubble_text(pt, rgb, b)
            except Exception as e:
                raise OCRError(f"Tesseract çalışmadı: {e}")
            if not res:
                continue
            text, (x0, y0, x1, y1) = res
            letters = [c for c in text if c.isalpha()]
            if _is_rectangular_bubble(b["poly"]) and (_looks_like_sign(text) or _is_bare_title(text)):
                continue
            regs.append(dict(
                box=[int(y0 / H * 1000), int(x0 / W * 1000), int(y1 / H * 1000) + 1, int(x1 / W * 1000) + 1],
                kind="speech", font="comic", slant=False, caps=sum(c.isupper() for c in letters) / len(letters) > 0.8,
                color="black", src=text, tr="", skip=False, size_mul=1.0, bubble=bubbles.to_norm(b["poly"], W, H)))
            taken.append(b)
        words = _words(img, tesseract_path)
        if taken:
            def inside(w):
                cx, cy = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
                return any(cv2.pointPolygonTest(b["poly"].astype(np.int32), (float(cx), float(cy)), False) >= 0 for b in taken)
            words = [w for w in words if not inside(w)]

    groups = _group(_lines(words))
    hs = [ln["y1"] - ln["y0"] for g in groups for ln in g]
    med_h = statistics.median(hs) if hs else 0

    for g in groups:
        g.sort(key=lambda l: l["y0"])
        text = " ".join(l["text"] for l in g).strip()
        letters = [c for c in text if c.isalpha()]
        x0, y0 = min(l["x0"] for l in g), min(l["y0"] for l in g)
        x1, y1 = max(l["x1"] for l in g), max(l["y1"] for l in g)
        piece = (x0, y0, x1, y1, text) if letters and len(text.split()) <= 2 else None
        if len(letters) < 2:
            if piece:
                leftovers.append(piece)
            continue
        if not any(sum(c.isalpha() for c in w["t"]) >= 3 and w["conf"] >= 70 for l in g for w in l["ws"]):
            if not (any(w["conf"] >= 60 for l in g for w in l["ws"]) and _is_short_dialogue(text)):
                _drop(text, "düşük-güven")
                if piece:
                    leftovers.append(piece)
                continue
        lh = statistics.median(l["y1"] - l["y0"] for l in g)

        if comps is not None:
            bx = (x0, y0, x1, y1)
            why = None
            if _TITLE_RE.search(text) and not _is_bare_title(text):
                why = "başlık"                          # "Chapter 10: <başlık>" çevrilir
            elif _NOTE_RE.search(text):
                why = "not"                             # "*SIGN: HOSPITAL" gibi çevirmen/tabela notları çevrilir
            elif _is_narration_box(gray_full, comps, bx):
                why = "kutu"
            elif KEEP_UNCLOSED_BUBBLES and _is_unclosed_bubble(gray_full, comps, bx, text, len(g), lh, med_h):
                why = "açık-balon"
            elif KEEP_SCREENTONE_DIALOGUE and _is_screentone_dialogue(gray_full, bx, text, len(g), lh, med_h):
                why = "iç-ses"
            elif KEEP_STYLIZED_DIALOGUE and _is_stylized_dialogue(text, lh, med_h):
                why = "stilize"
            elif KEEP_PLAIN_BACKGROUND_TEXT and _is_plain_background_text(gray_full, comps, bx, text):
                why = "düz-zemin"
            elif KEEP_STYLIZED_DIALOGUE and (_is_short_dialogue(text) or _is_trailing_word(text, lh, med_h)):
                why = "kısa-replik"
            elif _is_vertical_bubble_text(gray_full, bx, text, g):
                why = "dikey-balon"
            elif KEEP_STYLIZED_DIALOGUE and _is_screen_text(text, [w["conf"] for l in g for w in l["ws"]]):
                why = "ekran-yazısı"
            if not why:
                _drop(text, "balon-dışı")
                if piece:
                    leftovers.append(piece)
                continue

        caps = sum(c.isupper() for c in letters) / len(letters) > 0.8
        shout = med_h and lh > 1.7 * med_h and text.rstrip().endswith("!")
        regs.append(dict(
            box=[int(y0 / H * 1000), int(x0 / W * 1000), int(y1 / H * 1000) + 1, int(x1 / W * 1000) + 1],
            kind="shout" if shout else "speech", font="shout" if shout else "comic",
            slant=False, caps=bool(caps), color="black", src=_join(l["text"] for l in g), tr="", skip=False, size_mul=1.0,
            bubble=None, free=bool(comps is not None and why in ("stilize", "kısa-replik", "düz-zemin", "ekran-yazısı", "not")),
            vbubble=(_vertical_bubble_poly(gray_full, (x0, y0, x1, y1), W, H)
                     if comps is not None and why == "dikey-balon" else None),
            _lh=lh))

    _attach_leftovers(regs, leftovers, W, H, med_h or (page_med if eng == "rapid" else 0),
                      bubs=(bubs if eng == "rapid" else ()))
    for r in regs:
        r.pop("_lh", None)
        if r.get("vbubble") is None:
            r.pop("vbubble", None)
    regs = [r for r in regs if not any(re.search(p, r["src"], re.I) for p in IGNORE_TEXT)]
    regs = [r for r in regs if not (r.get("bubble") is None and (_looks_like_sign(r["src"]) or _is_bare_title(r["src"])))]
    # Sayfa boyunun %6'sından iri, ünlem/soru ile bitmeyen 1-3 harflik parça: dev ses efektinin bir kısmı
    # ("WO-"); kesme işaretli kısaltmalar ("I'M") ise gerçek replik başlangıcıdır, korunur.
    regs = [r for r in regs if not (r["box"][2] - r["box"][0] > 60 and sum(c.isalpha() for c in r["src"]) <= 3
                                    and not r["src"].rstrip().endswith(("!", "?"))
                                    and not re.search(r"[A-Za-z]['’][A-Za-z]", r["src"]))]
    # Dikey bağırışın hemen üstünde ayrı okunmuş kısa başlangıç ("I'M" + "FALLING!") tek bölgede birleştirilir.
    changed_st = True
    while changed_st and len(regs) > 1:
        changed_st = False
        for i, a in enumerate(regs):
            at = a.get("src", "").strip()
            if len(at.split()) > 2 or re.search(r"[.!?]$", at):
                continue
            ay0, ax0, ay1, ax1 = a["box"]
            ah, aw = max(1, ay1 - ay0), max(1, ax1 - ax0)
            for j, b in enumerate(regs):
                if i == j:
                    continue
                by0, bx0, by1, bx1 = b["box"]
                bh, bw = max(1, by1 - by0), max(1, bx1 - bx0)
                vgap = by0 - ay1
                hov = min(ax1, bx1) - max(ax0, bx0)
                if -0.25 * ah <= vgap <= 0.35 * ah and hov >= 0.5 * min(aw, bw) and bh >= 1.8 * bw:
                    m = _merge_two(a, b)
                    for bkey in ("bubble", "vbubble"):
                        if m.get(bkey) is not None:
                            bm = bubbles.mask((H, W), m[bkey])
                            bm[max(0, int(ay0 * H / 1000) - 4):min(H, int(ay1 * H / 1000) + 4),
                               max(0, int(ax0 * W / 1000) - 4):min(W, int(ax1 * W / 1000) + 4)] = 1
                            k_c = max(7, int(0.4 * ah * H / 1000)) | 1
                            bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((k_c, k_c), np.uint8))
                            cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if cnts:
                                c_ = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
                                m[bkey] = bubbles.to_norm(c_, W, H)
                    regs[i] = m
                    del regs[j]
                    changed_st = True
                    break
            if changed_st:
                break
    regs = _dedup_regions(regs)
    merge_hyphen_splits(regs)
    regs = [r for r in regs if not is_ocr_junk(r, regs)]
    if eng == "rapid" and TEXT_DET:
        regs = _join_rescued(regs, W, H)
    for r in regs:                                     # dikey balon: harfler yan yana dizilip yeniden okunur
        poly_v = r.get("vbubble")
        if not poly_v and r.get("bubble") and len(str(r.get("src", "")).split()) == 1:
            ry0, rx0, ry1, rx1 = r["box"]
            if (ry1 - ry0) * H >= 2.2 * max(1, (rx1 - rx0) * W):
                poly_v = r["bubble"]
        if poly_v and not r.get("_vread"):
            try:
                t2 = _read_vertical_text(rgb, poly_v, W, H)
                if t2 and sum(c.isalpha() for c in t2) > sum(c.isalpha() for c in r["src"]):
                    r["src"] = t2
            except Exception:
                pass
    if credit_words:
        from . import credits
        regs += credits.regions_from_lines(credit_words, W, H, regs)
    for r in regs:
        r["clean_box"] = list(r["box"])
    regs.sort(key=lambda r: (round(r["box"][0] / 150), -r["box"][1] if rtl else r["box"][1]))
    return regs