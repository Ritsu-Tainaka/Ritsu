"""Resmi İngilizce sürümün künye yazılarını bulur: "TRANSLATION: ...  LETTERING: ..." gibi.
Bu bölgeler çevrilmez, yalnızca silinir (yerine bir şey yazılmaz)."""
import re

# Etiketin ardından ":" ya da "BY" gelmeli; böylece konuşma içindeki "translation" kelimesi yakalanmaz.
_LABELS = (r"TRANSLATION|TRANSLATED|TRANSLATOR|LETTERING|LETTERED|LETTERER|LETTERS|TOUCH[\s-]?UP(?:\s+ART)?"
           r"|ENGLISH\s+ADAPTATION|ADAPTATION|ADAPTED|EDITOR|EDITING|EDITED|TYPESETTING|TYPESETTER|TYPESET"
           r"|PROOFREADING|PROOFREADER|PROOFREAD|CLEANING|CLEANER|CLEANUP|CLEAN[\s-]UP|REDRAWS?|REDRAWN"
           r"|DESIGN|DESIGNER|RAWS?|SCANLATION|SCANS?|TL|TS|PR|QC")
# Etiket yazının başında olmalı (künyeler hep etiketle başlar; konuşmanın ortasındaki "...translation: ..." sayılmaz).
_RX = re.compile(rf"^[^A-Z0-9]{{0,3}}(?:{_LABELS})(?:\s*(?:&|/|,|\+|AND)\s*(?:{_LABELS}))*\s*(?:[:：]|BY\b)", re.I)


def is_credit_text(t):
    t = " ".join(str(t or "").split())
    if not t or len(t) > 160:
        return False
    return bool(_RX.match(t.upper()))


def _row_overlap(a, b):
    """İki kutunun (y0, x0, y1, x1; 0-1000) dikeyde ne kadar örtüştüğü (küçük kutuya göre)."""
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    return max(0.0, hi - lo) / max(1e-6, min(a[2] - a[0], b[2] - b[0]))


def mark(regions):
    """Künye bölgelerini r["credit"] = True ile işaretler. Etiketle aynı satırdaki, ona bitişik kısa
    büyük harfli parçalar (OCR adı ayrı kutu olarak bulduysa: "KUMAR SIVASUBRAMANIAN") da işaretlenir.
    Dönüş: işaretlenen bölge sayısı."""
    regs = [r for r in regions or [] if r.get("box")]
    hits = [r for r in regs if is_credit_text(r.get("src", ""))]
    for r in hits:
        r["credit"] = True
    changed = True
    while changed and hits:
        changed = False
        for r in regs:
            if r.get("credit"):
                continue
            t = " ".join(str(r.get("src", "")).split())
            if not t or len(t.split()) > 5 or t != t.upper():
                continue
            if re.match(r"^(?:STORY|ART|STORY\s+AND\s+ART|STORY\s*&\s*ART|BY)\b", t):
                continue                                   # mangakanın imzası ("BY YUKINOBU TATSU") korunur
            for h in [x for x in regs if x.get("credit")]:
                a, b = r["box"], h["box"]
                hgt = max(a[2] - a[0], b[2] - b[0])
                gap = max(a[1] - b[3], b[1] - a[3])        # yatay boşluk (0-1000)
                if _row_overlap(a, b) >= 0.5 and gap <= 3 * hgt:
                    r["credit"] = True
                    changed = True
                    break
    return sum(1 for r in regs if r.get("credit"))


def regions_from_lines(lines, W, H, regs=()):
    """OCR satırlarından (px: x0, y0, x1, y1, t) künye bölgeleri üretir; var olan bölgelerle çakışanlar atlanır."""
    out = []
    for w in lines or []:
        if not is_credit_text(w.get("t", "")):
            continue
        b = [int(w["y0"] / H * 1000), int(w["x0"] / W * 1000), int(w["y1"] / H * 1000) + 1, int(w["x1"] / W * 1000) + 1]
        if any(min(b[2], r["box"][2]) > max(b[0], r["box"][0]) and min(b[3], r["box"][3]) > max(b[1], r["box"][1])
               for r in list(regs) + out if r.get("box")):
            continue
        out.append(dict(box=b, clean_box=list(b), kind="credit", font="comic", slant=False, caps=True, color="black",
                        src=w["t"], tr="", skip=True, credit=True, size_mul=1.0, bubble=None, free=False))
    return out
