"""Antigravity görsel denetim ve otonom düzeltme ajanı.

Üretilmiş (çevrilmiş + dizilmiş) manga sayfasını orijinal sayfayla piksel düzeyinde
karşılaştırır; OCR hatalarını, eksik/yanlış çevirileri, silinmemiş İngilizce kalıntıları,
çizime taşan silme alanlarını ve dizgi/taşma sorunlarını tespit edip pXXXX.json üzerinde
düzeltir ve sayfayı yeniden çizer.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from . import fonts, settings as S
from .gemini import (
    AntigravityCLI,
    GeminiError,
    GeminiTimeout,
    Stopped,
    _kill_proc,
    _parse_json,
)

VALID_FONTS = tuple(fonts.BUILTIN.keys())

VISUAL_QA_PROMPT = """You are an autonomous manga quality-assurance and typesetting repair agent (English -> Turkish).
You have access to the `read_file` tool. Use it to inspect the images for Page {page_num} in this folder:
1. Original English page: "{orig_path}"
2. Rendered Turkish page (current output): "{rendered_path}"
3. Numbered region overlay on the rendered page (each box is labeled #0, #1, #2...): "{overlay_path}"
{crops_block}
Current regions JSON for this page (all coordinates are [y0, x0, y1, x1] in 0..1000 normalized page space):
{regions_json}{dropped_block}{auto_block}{glossary_block}{style_block}

STEP 1: Call `read_file` on ALL images listed above (original, rendered, overlay AND every zoom sheet) so you can compare the original page and the rendered page side by side. The zoom sheets are the most reliable way to see small leftovers and tiny text: check every pair on them.
STEP 2: Carefully compare EVERY speech bubble, caption, screen/phone text, and panel between the original page and the rendered page. Look for REAL defects:
  A. OCR / Translation errors:
     - Misread English words in `src` causing wrong Turkish `tr`, wrong speaker/person, untranslated or `missing` bubbles, or awkward/cut-off Turkish.
     - Important dialogue/caption/phone text present on the original page that OCR completely missed -> use `add`.
       Typical misses: chapter titles ("CHAPTER 31: ..." must become "Bölüm 31: ..."), small side notes/labels next to
       characters, slanted/rotated notes, signs that carry story meaning. Pure sound effects (SFX) stay untranslated.
     - Two separate bubbles merged into one region (one Turkish text spanning two bubbles) -> `update` the first
       region's `box`/`tr` to its own bubble and `add` the second bubble. One bubble split into two regions -> put the
       whole Turkish sentence in one region (`update`) and `delete` the other.
  B. Erasure / Inpainting errors (silinen yerler):
     - Leftover/uncleaned original English letters still visible around or inside a bubble -> expand `clean_box` (in 0..1000) to cover the leftover English letters cleanly without hitting bubble borders/artwork.
     - Leftover English that is still visible although `clean_box` already covers it (text on screentone dots, on hair,
       on artwork, inside a panel) -> set `"erase_full": true` (the whole clean_box is repainted by the inpainting
       model). Expanding `clean_box` again will NOT help in that case.
     - Turkish text placed far away from where the original English was (e.g. in the middle of a panel) or squeezed
       into a wrong white area -> the renderer mistook a panel/artwork area for a speech bubble: set `"nobubble": true`
       (text is then erased and typeset inside its own `box`). NEVER set `nobubble` for text that really is inside a
       speech bubble: the bubble shape is then ignored and the Turkish comes out tiny or spills out of the bubble.
     - `erase_full` is ONLY for leftovers that are still visible. Do not set it as a precaution, and never on a large box
       over artwork (faces, bodies, clothes): the repainted area becomes a blurry smudge.
     - Important artwork, faces, panel lines, or pure SFX accidentally erased or overwritten -> shrink `clean_box` or set `skip: true` (or `delete` if it's a pure false-positive OCR on artwork).
  C. Typesetting / Layout errors (dizgi):
     - Text overflowing the bubble (`overflow: true` or visibly crossing bubble border) -> shorten `tr` slightly if possible, reduce `size_mul` (e.g. 0.85 or 0.75), or adjust `box`.
     - Text way too tiny or way too large for its bubble -> adjust `size_mul` (between 0.5 and 1.8).
     - Text placed off-center or overlapping another bubble -> adjust `box` [y0, x0, y1, x1].
     - Wrong font style (`font`: one of comic, comic_light, shout, rounded, serif, handwriting, condensed), `caps`, or `slant`.
     - Original text is rotated/tilted (notes, signs, text leaning along artwork) but the Turkish is straight -> set
       `angle` in degrees (-45..45, positive = clockwise, as it looks on the page).

RULES:
- Do NOT make unnecessary cosmetic tweaks if a bubble already looks clean, accurate, well-erased, and well-typeset!
- Do NOT touch pure background SFX unless it was wrongly erased/mangled.
- Do NOT invent coordinates wildly: use the existing region's `box`/`clean_box` and the numbered overlay as your reference (0..1000).
- If the AUTOMATED CHECK section lists problems, verify each one on the images and fix every one that is real.
- Return ONLY a single raw JSON object (no markdown fences, no extra prose) with this exact schema:
{{
  "ok": true or false,
  "summary": "<short Turkish summary of issues found/fixed, or 'Sorun bulunmadı' if ok>",
  "updates": [
    {{
      "index": <integer region index from regions JSON>,
      "reason": "<short Turkish reason>",
      "src": "<optional corrected English>",
      "tr": "<optional corrected Turkish>",
      "box": [y0, x0, y1, x1],
      "clean_box": [y0, x0, y1, x1],
      "size_mul": 0.9,
      "font": "comic",
      "caps": true,
      "slant": false,
      "angle": 0,
      "nobubble": false,
      "erase_full": false,
      "skip": false
    }}
  ],
  "adds": [
    {{
      "reason": "<short Turkish reason>",
      "box": [y0, x0, y1, x1],
      "clean_box": [y0, x0, y1, x1],
      "src": "<original English text>",
      "tr": "<Turkish translation>",
      "font": "comic",
      "caps": true,
      "slant": false,
      "angle": 0,
      "nobubble": false,
      "erase_full": false,
      "size_mul": 1.0
    }}
  ],
  "deletes": [
    {{"index": <integer region index>, "reason": "<short Turkish reason>"}}
  ]
}}
Only include fields you actually want to change inside each `updates` item. If the page has no real issues, return {{"ok": true, "summary": "Sorun bulunmadı", "updates": [], "adds": [], "deletes": []}}.
"""


FOCUS_HEAD = """IMPORTANT - TARGETED FIX MODE. The user looked at Page {page_num} and reported this specific problem (in Turkish):
<<<
{focus}
>>>
Your ONLY job is to locate this reported problem on the page and fix it. Do NOT audit the rest of the page and do NOT
change any region that is not related to the reported problem. Work fast: read the original, rendered and overlay
images first; open a zoom sheet only if you need a closer look at the region(s) the user is talking about.
If the user mentions a bubble/text by its content, find the matching region in the regions JSON by its `src`/`tr`.
If the user's wording asks for a specific Turkish text, use exactly that text.

"""

FOCUS_TAIL = """

REMINDER (TARGETED FIX MODE): Ignore every other defect on the page. Return changes ONLY for the problem the user
reported above. In `summary`, say in short Turkish what you changed for the user's problem (or why nothing could be
changed). If you really cannot find the reported problem, return ok=true with empty lists and explain it in `summary`.
"""


def _resize_for_qa(img, max_side=1500):
    im = img.convert("RGB")
    w, h = im.size
    m = max(w, h)
    if m <= max_side:
        return im
    sc = max_side / float(m)
    return im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.LANCZOS)


def make_overlay_image(rendered_img, regions, max_side=1500):
    """Çevrilmiş sayfanın kopyasına her bölgenin kutusunu ve #index etiketini çizer."""
    im = _resize_for_qa(rendered_img, max_side=max_side).copy()
    draw = ImageDraw.Draw(im)
    W, H = im.size
    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(min(W, H) * 0.018)))
    except Exception:
        font = ImageFont.load_default()

    for idx, r in enumerate(regions or ()):
        box = r.get("box")
        if not box or len(box) != 4:
            continue
        y0, x0, y1, x1 = box
        px0, py0 = int(x0 * W / 1000.0), int(y0 * H / 1000.0)
        px1, py1 = int(x1 * W / 1000.0), int(y1 * H / 1000.0)
        if r.get("overflow") or r.get("missing"):
            col = (255, 45, 45)
        elif r.get("skip") or r.get("credit"):
            col = (140, 140, 140)
        else:
            col = (0, 180, 255)
        draw.rectangle([px0, py0, px1, py1], outline=col, width=2)
        tag = f"#{idx}"
        tb = draw.textbbox((px0, max(0, py0 - 20)), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = max(0, min(W - tw - 6, px0))
        ty = max(0, py0 - th - 4)
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=col)
        draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 255), font=font)
    return im


def _active_regions(regions):
    """Çizimde gerçekten silinip Türkçesi yazılan bölgeler (indeksleriyle)."""
    out = []
    for idx, r in enumerate(regions or ()):
        if r.get("skip") or r.get("credit") or not str(r.get("tr", "")).strip() or not r.get("box"):
            continue
        if _fold(r.get("src")) and _fold(r.get("src")) == _fold(r.get("tr")):
            continue                                   # çevirisi aynısı (ünlem vb.): çizime dokunulmaz
        out.append((idx, r))
    return out


def make_crop_sheets(orig_img, rendered_img, regions, max_pairs=14, sheet_w=1500, cell_h=300):
    """Her bölge için orijinal | çevrilmiş yakın plan çifti (#indeks etiketli). Küçük yazı, kalan İngilizce
    harfler ve taşmalar tüm sayfa görüntüsünde gözden kaçıyordu. Dönüş: görsel listesi."""
    o = orig_img.convert("RGB")
    rd = rendered_img.convert("RGB")
    if rd.size != o.size:
        rd = rd.resize(o.size, Image.LANCZOS)
    W, H = o.size
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    pairs = []
    for idx, r in _active_regions(regions):
        bx = list(r.get("box"))
        cb = r.get("clean_box") or bx
        y0, x0 = min(bx[0], cb[0]), min(bx[1], cb[1])
        y1, x1 = max(bx[2], cb[2]), max(bx[3], cb[3])
        py, px = max(25.0, (y1 - y0) * 0.35), max(25.0, (x1 - x0) * 0.35)
        crop = (int(max(0, x0 - px) * W / 1000), int(max(0, y0 - py) * H / 1000),
                int(min(1000, x1 + px) * W / 1000), int(min(1000, y1 + py) * H / 1000))
        if crop[2] - crop[0] < 8 or crop[3] - crop[1] < 8:
            continue
        a, b = o.crop(crop), rd.crop(crop)
        sc = min(cell_h / a.height, (sheet_w / 2 - 30) / a.width, 2.5)
        sz = (max(1, int(a.width * sc)), max(1, int(a.height * sc)))
        a, b = a.resize(sz, Image.LANCZOS), b.resize(sz, Image.LANCZOS)
        cell = Image.new("RGB", (sz[0] * 2 + 18, sz[1] + 30), (255, 255, 255))
        cell.paste(a, (0, 30))
        cell.paste(b, (sz[0] + 18, 30))
        d = ImageDraw.Draw(cell)
        d.rectangle([sz[0] + 4, 30, sz[0] + 13, 30 + sz[1]], fill=(255, 45, 45))
        d.text((4, 4), f"#{idx}  sol: orijinal | sag: ceviri", fill=(200, 0, 0), font=font)
        pairs.append(cell)
        if len(pairs) >= max_pairs * 2:
            break
    sheets = []
    for k in range(0, len(pairs), max_pairs):
        group = pairs[k:k + max_pairs]
        rows, row, row_w = [], [], 0
        for c in group:
            if row and row_w + c.width > sheet_w:
                rows.append(row)
                row, row_w = [], 0
            row.append(c)
            row_w += c.width + 12
        if row:
            rows.append(row)
        hh = sum(max(c.height for c in rw) + 12 for rw in rows)
        ww = max(sum(c.width + 12 for c in rw) for rw in rows)
        sheet = Image.new("RGB", (ww, hh), (235, 235, 235))
        y = 0
        for rw in rows:
            x = 0
            for c in rw:
                sheet.paste(c, (x, y))
                x += c.width + 12
            y += max(c.height for c in rw) + 12
        sheets.append(sheet)
    return sheets


_TR_FOLD = str.maketrans("İIıŞşĞğÜüÖöÇçÂâÎîÛû", "IIISSGGUUOOCCAAIIUU")


def _fold(t):
    import unicodedata
    t = str(t or "").translate(_TR_FOLD)
    t = unicodedata.normalize("NFKD", t).upper()
    return "".join(c for c in t if c.isalnum())


def _tokens(t):
    import unicodedata
    t = str(t or "").translate(_TR_FOLD).replace("’", "'")
    t = unicodedata.normalize("NFKD", t).upper()
    t = re.sub(r"'[A-Z]{1,3}\b", "", t)                # HE'S -> HE, DAICHI'NIN -> DAICHI
    return [w for w in re.findall(r"[A-Z0-9]+", t) if len(w) >= 2]


def find_leftovers(rendered_img, analysis):
    """Çizilmiş sayfada hâlâ okunabilen İngilizce yazıyı (silinememiş orijinal) bulur.
    RapidOCR çizilmiş sayfayı okur; bir satırın Türkçe olmayan kelimeleri, o satırın üstünde durduğu bölgenin
    İngilizce metniyle eşleşiyorsa o bölgenin orijinal yazısı silinmemiş demektir.
    Dönüş: {bölge_indeksi: okunan_metin}. OCR yoksa boş sözlük."""
    try:
        import numpy as np
        from . import models
        if not models.rapid_installed():
            return {}
        lines = models.rapid_lines(np.asarray(rendered_img.convert("RGB")))
    except Exception:
        return {}
    if not lines:
        return {}
    regions = analysis.get("regions", [])
    act = _active_regions(regions)
    if not act:
        return {}
    W, H = rendered_img.size
    tr_words = set()
    for _, r in act:
        tr_words.update(_tokens(r.get("tr")))
    found = {}
    for ln in lines:
        if float(ln.get("conf", 0)) < 55:
            continue
        toks = [t for t in _tokens(ln.get("t")) if t not in tr_words]
        if not toks or max(len(t) for t in toks) < 3:
            continue
        cx = (ln["x0"] + ln["x1"]) / 2 * 1000.0 / W
        cy = (ln["y0"] + ln["y1"]) / 2 * 1000.0 / H
        best = None
        for idx, r in act:
            b = r.get("clean_box") or r["box"]
            m = 15.0
            if not (b[0] - m <= cy <= b[2] + m and b[1] - m <= cx <= b[3] + m):
                continue
            src = set(_tokens(r.get("src")))
            if not src:
                continue
            hit = sum(1 for t in toks if t in src) / float(len(toks))
            if hit >= 0.6 and (best is None or hit > best[0]):
                best = (hit, idx)
        if best is not None:
            found.setdefault(best[1], []).append(str(ln.get("t", "")).strip())
    return {k: " / ".join(v) for k, v in found.items()}


def _bubble_suspicious(r, W, H):
    """Bölgeye bağlanan balon şüpheli mi? (panelin tamamı ya da yazıdan küçük bir boşluk balon sanılmış)."""
    poly = r.get("bubble")
    if not poly or isinstance(poly, str):
        return False
    try:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        b_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        y0, x0, y1, x1 = r["box"]
        r_area = max(1.0, (x1 - x0) * (y1 - y0))
    except Exception:
        return False
    return b_area > 6.0 * r_area or b_area < 1.2 * r_area


def auto_fix_leftovers(analysis, leftovers, W=1000, H=1000):
    """Silinmemiş İngilizce kalan bölgeleri kademeli düzeltir: önce kutunun tamamı silinir (erase_full);
    balon şüpheliyse balon da bırakılır (nobubble). Zaten iki adım da uygulanmışsa kutu biraz büyütülür.
    Dönüş: açıklama listesi (boşsa yapılacak bir şey kalmamıştır)."""
    notes = []
    regions = analysis.get("regions", [])
    for idx, txt in sorted(leftovers.items()):
        if not (0 <= idx < len(regions)):
            continue
        r = regions[idx]
        did = []
        if not r.get("erase_full"):
            r["erase_full"] = True
            did.append("erase_full")
        # Balon yalnızca gerçekten şüpheliyse bırakılır. Eskiden ikinci turda ('erase_full' zaten varken) doğru
        # bulunmuş balon da atılıyor, yazı dar OCR kutusuna minicik dizilip balondan taşıyordu.
        if not r.get("nobubble") and _bubble_suspicious(r, W, H):
            r["nobubble"] = True
            r.pop("bubble", None)
            r.pop("wbubble", None)
            did.append("nobubble")
        if not did:
            cb = _clamp_box(r.get("clean_box") or r.get("box"))
            if cb and not r.get("_auto_grown"):
                gy, gx = max(4, (cb[2] - cb[0]) * 0.12), max(4, (cb[3] - cb[1]) * 0.12)
                nb = _clamp_box([cb[0] - gy, cb[1] - gx, cb[2] + gy, cb[3] + gx])
                if nb:
                    r["clean_box"] = nb
                    r["_auto_grown"] = True
                    did.append("clean_box+")
        if did:
            notes.append(f"#{idx} ({', '.join(did)}): silinmemiş İngilizce kaldı ('{txt[:40]}') [otomatik]")
    return notes


def _compact_regions(regions):
    out = []
    for idx, r in enumerate(regions or ()):
        entry = {
            "index": idx,
            "box": [round(float(v), 1) for v in (r.get("box") or [0, 0, 0, 0])],
            "src": str(r.get("src", "")),
            "tr": str(r.get("tr", "")),
            "skip": bool(r.get("skip", False)),
            "font": str(r.get("font", "comic")),
            "caps": bool(r.get("caps", True)),
            "slant": bool(r.get("slant", False)),
            "size_mul": round(float(r.get("size_mul", 1.0) or 1.0), 2),
        }
        if r.get("clean_box") and r.get("clean_box") != r.get("box"):
            entry["clean_box"] = [round(float(v), 1) for v in r["clean_box"]]
        if r.get("overflow"):
            entry["overflow"] = True
        if r.get("missing"):
            entry["missing"] = True
        if r.get("credit"):
            entry["credit"] = True
        for k in ("nobubble", "erase_full"):
            if r.get(k):
                entry[k] = True
        if r.get("angle"):
            try:
                entry["angle"] = round(float(r["angle"]), 1)
            except (TypeError, ValueError):
                pass
        out.append(entry)
    return out


def _clamp_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        y0, x0, y1, x1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    y0, y1 = sorted((max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))))
    x0, x1 = sorted((max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))))
    if y1 - y0 < 6 or x1 - x0 < 6:
        return None
    return [int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1))]


def _clamp_angle(v):
    try:
        a = float(v)
    except (TypeError, ValueError):
        return None
    a = max(-45.0, min(45.0, a))
    return 0.0 if abs(a) < 2.0 else round(a, 1)


def _box_moved_much(old, new):
    if not old or not new or len(old) != 4 or len(new) != 4:
        return True
    return any(abs(float(a) - float(b)) >= 12 for a, b in zip(old, new))


def apply_qa_patch(analysis, patch):
    """Ajanın döndürdüğü JSON düzeltmelerini güvenli biçimde analysis['regions'] üzerine uygular.
    Dönüş: (değişiklik_sayısı, açıklama_listesi)."""
    if not isinstance(patch, dict):
        return 0, []
    regions = analysis.setdefault("regions", [])
    changes = 0
    notes = []

    # 1) Güncellemeler (indeksler silme öncesi orijinal indekslere karşılık gelir)
    for upd in patch.get("updates") or []:
        if not isinstance(upd, dict):
            continue
        try:
            idx = int(upd.get("index"))
        except (TypeError, ValueError):
            continue
        if not (0 <= idx < len(regions)):
            continue
        r = regions[idx]
        changed_fields = []

        if "src" in upd and isinstance(upd["src"], str):
            val = upd["src"].strip()
            if val != str(r.get("src", "")):
                r["src"] = val
                changed_fields.append("src")

        if "tr" in upd and isinstance(upd["tr"], str):
            val = upd["tr"].strip()
            try:
                from .typeset import fix_typos
                val = fix_typos(val) if val else val
            except Exception:
                pass
            if val != str(r.get("tr", "")):
                r["tr"] = val
                r.pop("missing", None)
                r.pop("overflow", None)
                changed_fields.append("tr")

        if "skip" in upd and isinstance(upd["skip"], bool):
            if bool(r.get("skip", False)) != upd["skip"]:
                r["skip"] = upd["skip"]
                if not upd["skip"]:
                    r.pop("junk", None)
                changed_fields.append("skip")

        if "font" in upd and isinstance(upd["font"], str):
            f = upd["font"].strip()
            if f in VALID_FONTS and f != r.get("font", "comic"):
                r["font"] = f
                changed_fields.append("font")

        if "caps" in upd and isinstance(upd["caps"], bool):
            if bool(r.get("caps", True)) != upd["caps"]:
                r["caps"] = upd["caps"]
                changed_fields.append("caps")

        if "slant" in upd and isinstance(upd["slant"], bool):
            if bool(r.get("slant", False)) != upd["slant"]:
                r["slant"] = upd["slant"]
                changed_fields.append("slant")

        for key in ("nobubble", "erase_full"):
            if key in upd and isinstance(upd[key], bool):
                if bool(r.get(key, False)) != upd[key]:
                    if upd[key]:
                        r[key] = True
                    else:
                        r.pop(key, None)
                    if key == "nobubble":
                        r.pop("bubble", None)
                        r.pop("wbubble", None)
                    changed_fields.append(key)

        if "angle" in upd:
            ang = _clamp_angle(upd.get("angle"))
            if ang is not None and abs(ang - float(r.get("angle") or 0.0)) >= 1.0:
                if ang:
                    r["angle"] = ang
                else:
                    r.pop("angle", None)
                changed_fields.append("angle")

        if "size_mul" in upd:
            try:
                mul = round(max(0.5, min(1.8, float(upd["size_mul"]))), 2)
                if abs(mul - float(r.get("size_mul", 1.0) or 1.0)) >= 0.02:
                    r["size_mul"] = mul
                    r.pop("overflow", None)
                    changed_fields.append("size_mul")
            except (TypeError, ValueError):
                pass

        if "box" in upd:
            nb = _clamp_box(upd["box"])
            if nb and nb != list(r.get("box") or []):
                moved = _box_moved_much(r.get("box"), nb)
                r["box"] = nb
                r.pop("overflow", None)
                if moved:
                    r.pop("bubble", None)
                    r.pop("wbubble", None)
                if "clean_box" not in upd and not r.get("clean_box"):
                    r["clean_box"] = list(nb)
                changed_fields.append("box")

        if "clean_box" in upd:
            ncb = _clamp_box(upd["clean_box"])
            if ncb and ncb != list(r.get("clean_box") or []):
                r["clean_box"] = ncb
                changed_fields.append("clean_box")

        if changed_fields:
            changes += 1
            reason = str(upd.get("reason", "")).strip()
            notes.append(f"#{idx} ({', '.join(changed_fields)})" + (f": {reason}" if reason else ""))

    # 2) Silmeler (indeks kaymaması için büyükten küçüğe)
    del_indices = {}
    for item in patch.get("deletes") or []:
        if isinstance(item, int):
            idx, reason = item, ""
        elif isinstance(item, dict):
            try:
                idx = int(item.get("index"))
            except (TypeError, ValueError):
                continue
            reason = str(item.get("reason", "")).strip()
        else:
            continue
        if 0 <= idx < len(regions):
            del_indices[idx] = reason
    for idx in sorted(del_indices, reverse=True):
        del regions[idx]
        changes += 1
        reason = del_indices[idx]
        notes.append(f"#{idx} silindi" + (f": {reason}" if reason else ""))

    # 3) Yeni eklenen bölgeler (OCR'ın kaçırdığı balonlar)
    for add in patch.get("adds") or []:
        if not isinstance(add, dict):
            continue
        box = _clamp_box(add.get("box"))
        tr = str(add.get("tr", "")).strip()
        if not box or not tr:
            continue
        cbox = _clamp_box(add.get("clean_box")) or list(box)
        font = str(add.get("font", "comic")).strip()
        if font not in VALID_FONTS:
            font = "comic"
        try:
            mul = round(max(0.5, min(1.8, float(add.get("size_mul", 1.0) or 1.0))), 2)
        except (TypeError, ValueError):
            mul = 1.0
        try:
            from .typeset import fix_typos
            tr = fix_typos(tr)
        except Exception:
            pass
        new_r = {
            "box": box,
            "clean_box": cbox,
            "kind": "speech",
            "font": font,
            "slant": bool(add.get("slant", False)),
            "caps": bool(add.get("caps", True)),
            "color": "black",
            "src": str(add.get("src", "")).strip(),
            "tr": tr,
            "skip": False,
            "size_mul": mul,
            "qa_added": True,
        }
        # Denetim açıkça "nobubble" demedikçe balon aranır (eklenen yazıların çoğu balon içi replik çıktı;
        # varsayılan nobubble yazıyı minicik ve balondan taşmış diziyordu). Balon bulucu, kutunun %60'ı
        # balonun içinde değilse balonu kabul etmez; balon dışı notlar yine kendi kutusuna yazılır.
        if add.get("nobubble") is True:
            new_r["nobubble"] = True
            new_r["bubble"] = None
        if add.get("erase_full") is True:
            new_r["erase_full"] = True
        ang = _clamp_angle(add.get("angle"))
        if ang:
            new_r["angle"] = ang
        regions.append(new_r)
        changes += 1
        reason = str(add.get("reason", "")).strip()
        notes.append(f"yeni kutu eklendi ('{tr[:30]}')" + (f": {reason}" if reason else ""))

    return changes, notes


def _is_qa_json(text):
    if not text or "}" not in text:
        return False
    try:
        obj = _parse_json(text)
    except Exception:
        return False
    return isinstance(obj, dict) and any(k in obj for k in ("ok", "updates", "adds", "deletes", "summary"))


class AntigravityVisualQA:
    """Antigravity CLI'ı read_file aracıyla çalıştırarak orijinal ve çevrilmiş sayfayı görsel olarak denetler."""

    def __init__(self, cfg, stop=None, log=None):
        self.cfg = cfg
        self.stop = stop or threading.Event()
        self.log = log or (lambda m: None)
        self.read_timeout = 300
        self._cli = AntigravityCLI(
            cfg.get("model", "gemini-4-hydrogen"),
            rpm=cfg.get("rpm", 60),
            stop=self.stop,
            log=self.log,
            thinking_level=cfg.get("thinking_level", "medium"),
            translation_style=cfg.get("translation_style", "natural"),
            custom_prompt=cfg.get("custom_prompt", ""),
            agy_path=cfg.get("agy_path", ""),
        )

    def _bin(self):
        b = S.find_agy_bin(self.cfg.get("agy_path", ""))
        if not b:
            raise GeminiError(
                "Antigravity CLI (agy) bulunamadı. Görsel denetim için Antigravity CLI kurulu olmalıdır.",
                permanent=True,
            )
        return b

    def _run_agent(self, prompt, work_dir, model_name, effort):
        agy = self._bin()
        cmd = [
            agy,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "--add-dir", str(work_dir),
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
                cwd=str(work_dir),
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
            "stderr_lines": [],
            "last_ts": now0,
            "tools_called": 0,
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
                msg = json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"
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
                        if stype == "tool" and state == "ACTIVE":
                            box["tools_called"] += 1
                            # Araç çağrısından önceki ara yanıt parçaları temizlenir
                            box["chunks"].clear()
                            box["chars"] = 0
                        elif stype == "agent_response":
                            delta = su.get("text_delta") or ""
                            if delta:
                                box["chunks"].append(delta)
                                box["chars"] += len(delta)
                    elif kind == "result":
                        box["result"] = ev.get("result") or {}
                        break
            except Exception as e:
                box["err"] = e

        threading.Thread(target=stderr_reader, daemon=True).start()
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t0 = time.time()
        next_note = 25
        stall_limit = 150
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
                if waited >= self.read_timeout or idle >= stall_limit:
                    _kill_proc(proc)
                    joined = "".join(box["chunks"])
                    if _is_qa_json(joined):
                        box["result"] = {"status": "SUCCESS", "response": joined}
                        break
                    raise GeminiTimeout(f"Antigravity görsel denetimi {int(waited)} sn içinde tamamlayamadı.")
                if waited >= next_note:
                    self.log(f"    Antigravity sayfayı inceliyor... ({int(waited)} sn)")
                    next_note += 25
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
        finally:
            _kill_proc(proc)
            box["stderr"] = "".join(box["stderr_lines"]).strip()

        return proc.returncode, box

    def inspect_page(self, orig_img, rendered_img, analysis, page_num, glossary=(), auto_notes=(), leftovers=None,
                     focus=None):
        """Tek bir sayfayı orijinaliyle karşılaştırıp düzeltme JSON'u döndürür."""
        base_model, efforts = self._cli._resolve_model_and_efforts()
        tmp_dir = Path(tempfile.mkdtemp(prefix="mt_qa_"))
        try:
            orig_p = tmp_dir / "orig.jpg"
            rend_p = tmp_dir / "rendered.jpg"
            over_p = tmp_dir / "overlay.jpg"
            _resize_for_qa(orig_img).save(orig_p, "JPEG", quality=88)
            _resize_for_qa(rendered_img).save(rend_p, "JPEG", quality=88)
            make_overlay_image(rendered_img, analysis.get("regions", [])).save(over_p, "JPEG", quality=88)
            crop_paths = []
            try:
                for k, sh in enumerate(make_crop_sheets(orig_img, rendered_img, analysis.get("regions", []))):
                    cp = tmp_dir / f"zoom_{k + 1}.jpg"
                    sh.save(cp, "JPEG", quality=90)
                    crop_paths.append(str(cp))
            except Exception as e:
                self.log(f"    (yakın plan görseli hazırlanamadı: {e})")
            crops_block = ""
            if crop_paths:
                crops_block = ("4. Zoom sheets: for every translated region, LEFT = original crop, RIGHT = rendered crop, "
                               "labelled with its #index:\n" + "\n".join(f'   - "{c}"' for c in crop_paths) + "\n")
            dropped = [d for d in (analysis.get("dropped") or []) if isinstance(d, dict) and str(d.get("src", "")).strip()]
            dropped_block = ""
            if dropped:
                dropped_block = ("\n\nTexts the OCR saw but did NOT translate (reason in brackets). Most are sound effects and must "
                                 "stay as they are, but if one of them is dialogue, a chapter title, a note/label or a meaningful "
                                 "sign, `add` it:\n" + "\n".join(f"- \"{str(d['src'])[:90]}\" [{d.get('why', '')}]" for d in dropped[:30]))
            auto_lines = list(auto_notes or ())
            for idx, txt in sorted((leftovers or {}).items()):
                auto_lines.append(f"#{idx}: the original English is STILL READABLE on the rendered page ('{txt[:50]}')")
            auto_block = ""
            if auto_lines:
                auto_block = ("\n\nAUTOMATED CHECK (OCR on the rendered page; items marked [otomatik] were already changed by the "
                              "program, verify the result):\n" + "\n".join(f"- {a}" for a in auto_lines[:30]))

            gl_block = self._cli._glossary_text(glossary)
            st_block = self._cli._extra_instructions()
            regs_json = json.dumps(_compact_regions(analysis.get("regions", [])), ensure_ascii=False)
            prompt = VISUAL_QA_PROMPT.format(
                page_num=page_num,
                orig_path=str(orig_p),
                rendered_path=str(rend_p),
                overlay_path=str(over_p),
                crops_block=crops_block,
                dropped_block=dropped_block,
                auto_block=auto_block,
                regions_json=regs_json,
                glossary_block=gl_block,
                style_block=st_block,
            )
            focus = str(focus or "").strip()
            if focus:
                # Hedefli düzeltme: ajan yalnızca kullanıcının anlattığı soruna bakar.
                prompt = (FOCUS_HEAD.format(page_num=page_num, focus=focus[:2000])
                          + prompt + FOCUS_TAIL)

            eff_idx = 0
            last_err = None
            for attempt in range(3):
                if self.stop.is_set():
                    raise Stopped()
                effort = efforts[min(eff_idx, len(efforts) - 1)]
                rc, box = self._run_agent(prompt, tmp_dir, base_model, effort)
                res = box.get("result") or {}
                joined = "".join(box["chunks"])
                status = res.get("status") or ("SUCCESS" if (rc == 0 or _is_qa_json(joined)) and joined else "ERROR")
                err_msg = (res.get("error") or box.get("stderr") or "").strip()
                text = res.get("response") if isinstance(res.get("response"), str) and res.get("response") else joined

                if status == "SUCCESS" and text.strip():
                    try:
                        obj = _parse_json(text)
                        if isinstance(obj, dict):
                            return obj
                    except Exception as e:
                        last_err = GeminiError(f"Görsel denetim yanıtı JSON olarak okunamadı ({e}).", raw=text)
                        continue

                low_err = err_msg.lower()
                if "invalid model selection" in low_err or ("effort" in low_err and "not" in low_err):
                    if eff_idx + 1 < len(efforts):
                        eff_idx += 1
                        continue
                    raise GeminiError(f"Geçersiz Antigravity modeli ({base_model}): {err_msg[:240]}", permanent=True)
                if "authentication required" in low_err or "not authenticated" in low_err or "sign in" in low_err:
                    raise GeminiError(
                        "Antigravity CLI oturumu açık değil. Terminalde 'agy' çalıştırıp hesabınızla giriş yapın.",
                        permanent=True,
                    )
                if re.search(r"quota|exhausted|rate.?limit|429", low_err):
                    raise GeminiError(f"Antigravity kota/hız sınırı: {err_msg[:240]}", permanent=True)

                last_err = GeminiError(f"Görsel denetim hatası ({status}): {err_msg[:200] or 'boş yanıt'}", raw=text)
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))

            raise last_err or GeminiError("Antigravity görsel denetimi yanıt vermedi.")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _auto_pass(self, orig_img, cur_img, analysis, tries=2):
        """Ajan çağrılmadan önce/sonra: sayfada silinmemiş İngilizce kaldıysa programla düzeltip yeniden çizer.
        Dönüş: (görsel, değişiklik_sayısı, notlar, hâlâ_kalanlar)."""
        from .render import render_page

        notes, changes = [], 0
        left = find_leftovers(cur_img, analysis)
        for _ in range(max(0, tries)):
            if not left:
                break
            if self.stop.is_set():
                raise Stopped()
            W, H = cur_img.size
            n = auto_fix_leftovers(analysis, left, W, H)
            if not n:
                break
            notes.extend(n)
            changes += len(n)
            cur_img = render_page(orig_img, analysis, self.cfg, self.stop)
            left = find_leftovers(cur_img, analysis)
        return cur_img, changes, notes, left

    def review_and_fix_page(self, orig_img, rendered_img, analysis, page_num, glossary=(), max_rounds=1, focus=None):
        """Sayfayı orijinaliyle karşılaştırır; hata varsa düzeltip yeniden çizer.
        Her turda: (1) OCR ile silinmemiş İngilizce aranır ve programla düzeltilir, (2) Antigravity orijinal,
        çevrilmiş ve bölge bölge yakın plan görselleri karşılaştırıp düzeltme yollar, (3) düzeltme uygulanıp
        sayfa yeniden çizilir ve sonuç yine OCR ile doğrulanır (düzeltme işe yaramadıysa bir sonraki tura aktarılır).
        Dönüş: (son_görsel, toplam_değişiklik, özet_notları).
        focus verilirse (kullanıcının yazdığı sorun) yalnızca o soruna bakılır: otomatik tarama yapılmaz, tek tur."""
        from .render import render_page

        if str(focus or "").strip():
            return self.fix_reported_problem(orig_img, rendered_img, analysis, page_num, focus, glossary=glossary)

        cur_img = rendered_img
        total_changes = 0
        all_notes = []
        rounds = max(1, min(3, int(max_rounds or 1)))

        cur_img, n_auto, a_notes, left = self._auto_pass(orig_img, cur_img, analysis)
        total_changes += n_auto
        all_notes.extend(a_notes)
        pending = list(a_notes)

        rnd, extra = 0, 1
        while rnd < rounds:
            rnd += 1
            if self.stop.is_set():
                raise Stopped()
            patch = self.inspect_page(orig_img, cur_img, analysis, page_num, glossary=glossary,
                                      auto_notes=pending, leftovers=left)
            n_ch, notes = apply_qa_patch(analysis, patch)
            summary = str(patch.get("summary", "")).strip()
            if n_ch == 0:
                if not all_notes and summary:
                    all_notes.append(summary)
                break
            total_changes += n_ch
            all_notes.extend(notes)
            cur_img = render_page(orig_img, analysis, self.cfg, self.stop)
            # Düzeltme gerçekten işe yaradı mı? Silinmemiş yazı hâlâ okunuyorsa programla bir kademe daha.
            cur_img, n_auto, a_notes, left = self._auto_pass(orig_img, cur_img, analysis)
            total_changes += n_auto
            all_notes.extend(a_notes)
            pending = list(a_notes)
            # Son turdan sonra program sayfayı kendiliğinden değiştirdiyse (erase_full/nobubble), sonuç
            # denetime bir kez daha gösterilir; eskiden bu değişiklikler hiç bakılmadan kaydediliyordu.
            if rnd >= rounds and n_auto and extra > 0:
                rounds += 1
                extra -= 1
        if left:
            all_notes.append("UYARI: hâlâ silinemeyen İngilizce var: " +
                             ", ".join(f"#{k} '{v[:25]}'" for k, v in sorted(left.items())))
        return cur_img, total_changes, all_notes

    def fix_reported_problem(self, orig_img, rendered_img, analysis, page_num, focus, glossary=()):
        """Hedefli düzeltme: kullanıcının yazdığı sorun için tek bir Antigravity çağrısı yapar, yalnızca o
        sorunla ilgili düzeltmeyi uygular ve sayfayı yeniden çizer. Tüm sayfayı denetlemekten çok daha hızlıdır.
        Dönüş: (son_görsel, değişiklik_sayısı, notlar)."""
        from .render import render_page

        if self.stop.is_set():
            raise Stopped()
        patch = self.inspect_page(orig_img, rendered_img, analysis, page_num, glossary=glossary, focus=focus)
        n_ch, notes = apply_qa_patch(analysis, patch)
        summary = str(patch.get("summary", "")).strip()
        if n_ch == 0:
            return rendered_img, 0, ([summary] if summary else ["Değişiklik yapılmadı."])
        cur_img = render_page(orig_img, analysis, self.cfg, self.stop)
        if summary:
            notes = [summary] + list(notes)
        return cur_img, n_ch, notes
