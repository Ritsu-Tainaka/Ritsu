"""Bir sayfayı analiz sonucundan üretir (tamamen yerel, kota harcamaz)."""
import cv2
import numpy as np
from PIL import Image
from . import bubbles, clean, typeset


def _looks_like_sfx(r):
    if r.get("kind") in ("sfx", "sound"):
        return True
    tr = (r.get("tr") or "").strip()
    if tr.startswith("*") and tr.endswith("*") and len(tr) > 2:
        return True
    return False


def active(r, translate_sfx):
    if r.get("skip") or not r.get("tr", "").strip():
        return False
    if not translate_sfx and _looks_like_sfx(r):
        return False
    return True


def _group_masks(items, shape, grow=1.3, max_side=1100):
    """items: [(x0, y0, bool maske)]. Birbirine yakın maskeleri tek pencerede birleştirir; birleşik pencere
    tek tek pencerelerden çok büyümüyorsa (model girdisi küçültülünce ayrıntı kaybolmasın) birleştirir."""
    H, W = shape
    boxes = []
    for x0, y0, m in items:
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        boxes.append([x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1, [(x0, y0, m)]])
    side = lambda b: max(b[2] - b[0], b[3] - b[1])
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                su = max(u[2] - u[0], u[3] - u[1])
                if su <= max_side and su <= grow * max(side(a), side(b)) + 24:
                    boxes[i] = u + [a[4] + b[4]]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    out = []
    for x0, y0, x1, y1, parts in boxes:
        m = np.zeros((y1 - y0, x1 - x0), bool)
        for px, py, pm in parts:
            h, w = pm.shape
            sy0, sx0 = max(py, y0), max(px, x0)
            sy1, sx1 = min(py + h, y1), min(px + w, x1)
            if sy1 > sy0 and sx1 > sx0:
                m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] |= pm[sy0 - py:sy1 - py, sx0 - px:sx1 - px]
        out.append(((x0, y0), m))
    return out


def _needs_model(arr, org, m):
    """LaMa/AOT her çağrıda 512x512'lik bir görüntü işler (yavaş işlemcide 15-20 sn). Çok küçük/seyrek
    kırıntılar (<900 piksel ya da ince 1-5 px çizgiler) ve çevresi düz alanlar OpenCV Telea ile milisaniyede
    aynı kalitede silinir; model yalnızca gerçekten kalın harf + desenli (tram, çizim) zeminde çalışır."""
    ys, xs = np.nonzero(m)
    if not len(xs) or len(xs) < 900:
        return False
    if max(xs.max() - xs.min(), ys.max() - ys.min()) < 64 and len(xs) < 2500:
        return False
    if float(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max()) <= 2.6:
        return False
    x0, y0 = org
    H, W = arr.shape[:2]
    p = 12
    a0, b0 = max(0, x0 - p), max(0, y0 - p)
    a1, b1 = min(W, x0 + m.shape[1] + p), min(H, y0 + m.shape[0] + p)
    big = np.zeros((b1 - b0, a1 - a0), np.uint8)
    big[y0 - b0:y0 - b0 + m.shape[0], x0 - a0:x0 - a0 + m.shape[1]] = m
    ring = cv2.dilate(big, np.ones((2 * p + 1, 2 * p + 1), np.uint8)).astype(bool) & ~big.astype(bool)
    if ring.sum() < 30:
        return True
    gray = cv2.cvtColor(arr[b0:b1, a0:a1], cv2.COLOR_RGB2GRAY)
    return float(gray[ring].std()) >= 14


_LOAD_WARNED = set()


def _clean_spill(arr, r, bmask, inpaint):
    """Balonun dışına taşan yazı parçasını (balon kenarının ötesindeki son kelime, ör. "HER.") siler.
    Taşan harfler balonun beyazına bağlı beyaz bir konturun içinde durur: beyaz alan harf kalınlığı
    kadar kapatılınca harfler içeride kalır, çizimin geri kalanı (tram, saç) dışarıda kalır."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = clean.to_px(r["spill_box"], W, H)
    th = float((r.get("meas") or {}).get("text_h") or 0) or 0.012 * H
    pad = int(th)
    x0, y0, x1, y1 = max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    roi = arr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    white = (gray > 200).astype(np.uint8)
    n, lab = cv2.connectedComponents(white, connectivity=4)
    bm = bmask[y0:y1, x0:x1] > 0
    if n < 2:
        return
    ov = np.bincount(lab[bm].ravel(), minlength=n)
    ov[0] = 0
    if ov.max() == 0:
        return
    comp = (lab == int(ov.argmax())).astype(np.uint8)
    k = max(5, int(0.8 * th)) | 1
    closed = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ink = (closed > 0) & (comp == 0) & (gray < 160)
    # yalnızca balonun dışına (ya da kenarına) düşen harfler; balonun içi zaten temizlendi
    near_out = cv2.dilate((~bm).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ink &= near_out
    # Balon kenarı, diken çizgileri ve panel çerçevesi uzun, birbirine bağlı çizgilerdir; harfler ise
    # kendi başına duran küçük lekeler. Harf boyunu aşan ya da kırpılan koyu parçalar korunur.
    dark = (gray < 170).astype(np.uint8)
    far = cv2.distanceTransform((~bm).astype(np.uint8), cv2.DIST_L2, 3) > max(4.0, 0.3 * th)
    nd, dl, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    hh, ww = dark.shape
    okc = np.zeros(nd, bool)
    cand, seed = [], []
    for c in np.unique(dl[ink]):
        if c == 0:
            continue
        cx, cy, cw, ch = (int(v) for v in st[c, :4])
        if not (cw <= 1.6 * th and ch <= 1.6 * th and cx > 0 and cy > 0 and cx + cw < ww and cy + ch < hh):
            continue
        pts = np.column_stack(np.nonzero(dl == c)).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if max(rw, rh) > 4.5 * max(1.0, min(rw, rh)) and max(rw, rh) > 0.6 * th:
            continue                                   # ince uzun çizgi: diken/tarama, harf değil
        if len(pts) < 0.3 * cw * ch:
            continue                                   # eğik tek çizgi kutusunu doldurmaz; harfler doldurur
        cand.append((c, cx, cy, cw, ch))
        if float(far[dl == c].mean()) >= 0.3:          # balon kenarına yapışık değil, gerçekten dışarıda
            seed.append(c)
    if not seed or len(cand) > 12:                     # çok sayıda benzer parça = çizim deseni
        return
    # Aynı satırdaki komşu harfler ("HER." içindeki "R.") balonun kenarında kalsa da kelimeyle gider.
    box = {c: (cx, cy, cw, ch) for c, cx, cy, cw, ch in cand}
    acc, grown = set(seed), True
    while grown:
        grown = False
        for c, cx, cy, cw, ch in cand:
            if c in acc:
                continue
            for a in list(acc):
                ax, ay, aw, ah = box[a]
                gap = max(ax - (cx + cw), cx - (ax + aw), 0)
                vo = min(ay + ah, cy + ch) - max(ay, cy)
                if gap <= 0.6 * th and vo >= 0.3 * min(ah, ch):
                    acc.add(c)
                    grown = True
                    break
    # Tek başına kalan parça (bir diken, bir gölge çizgisi) kelime sayılmaz: en az iki harf yan yana olmalı.
    def near(a, c):
        ax, ay, aw, ah = box[a]
        cx, cy, cw, ch = box[c]
        gap = max(ax - (cx + cw), cx - (ax + aw), 0)
        return gap <= 0.6 * th and min(ay + ah, cy + ch) - max(ay, cy) >= 0.3 * min(ah, ch)
    acc = {a for a in acc if any(c != a and near(a, c) for c in acc)}
    if not acc:
        return
    okc[list(acc)] = True
    ink &= okc[dl] | (dark == 0)
    if ink.sum() < 0.05 * th * th:
        return
    m = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) & closed
    if inpaint is not None:
        inpaint(arr, (x0, y0), m.astype(bool))
        return
    bg = np.median(roi[comp > 0], axis=0) if comp.any() else np.array([255, 255, 255])
    roi[m > 0] = bg.astype(roi.dtype)


def _erase_credit(arr, box, defer=None):
    """Künye satırını harf harf siler: yalnızca etrafı açık renkle çevrili, harf boyundaki koyu parçalar
    (ağırlık merkezi OCR kutusunda) silinir. Eğik şerit kenarları, panel çizgileri, yakındaki imza ve
    taramalı çizim harf olarak sayılmadığı için korunur."""
    H, W = arr.shape[:2]
    bx0, by0, bx1, by1 = clean.to_px(box, W, H)
    bh, bw = by1 - by0, bx1 - bx0
    if bw < 3 or bh < 3:
        return
    p = max(2, int(bh * 0.3))
    x0, y0, x1, y1 = max(0, bx0 - p), max(0, by0 - p), min(W, bx1 + p), min(H, by1 + p)
    sub = arr[y0:y1, x0:x1]
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    inner = g[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
    hist = np.bincount(inner.ravel(), minlength=256)
    bg = int(hist[128:].argmax()) + 128 if hist[128:].sum() > 0.3 * inner.size else int(hist.argmax())
    dark = bg >= 128
    ink = ((g.astype(np.int16) < bg - 60) if dark else (g.astype(np.int16) > bg + 60)).astype(np.uint8)
    light = (np.abs(g.astype(np.int16) - bg) <= 40)
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return
    cand = [k for k in range(1, n) if st[k, 4] >= 15 and st[k, 3] < 0.85 * bh and st[k, 2] < 0.9 * bw]
    if not cand:
        return
    hs = np.array([st[k, 3] for k in cand], float)
    ws = np.array([st[k, 4] for k in cand], float)
    o = np.argsort(hs)
    lh = float(hs[o][np.searchsorted(np.cumsum(ws[o]), ws.sum() / 2)])   # alana göre ortanca harf boyu
    m = np.zeros_like(ink)
    for k in range(1, n):
        cx_, cy_ = cen[k]
        if not (bx0 <= cx_ + x0 < bx1 and by0 <= cy_ + y0 < by1):
            continue
        cx0, cy0, cw, ch_, area = st[k]
        if ch_ > 1.5 * lh or cw > 0.9 * bw:
            continue                                   # eğik/uzun çizgi, büyük şekil: harf değil (harfler kelime kelime birleşik olabilir)
        r_ = max(2, int(lh * 0.12))
        X0, Y0 = max(0, cx0 - r_), max(0, cy0 - r_)
        X1, Y1 = min(g.shape[1], cx0 + cw + r_), min(g.shape[0], cy0 + ch_ + r_)
        own = (lab[Y0:Y1, X0:X1] == k).astype(np.uint8)
        halo = cv2.dilate(own, np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)).astype(bool) & ~own.astype(bool)
        halo &= ~ink[Y0:Y1, X0:X1].astype(bool) | (lab[Y0:Y1, X0:X1] != k)
        if halo.any() and light[Y0:Y1, X0:X1][halo].mean() < 0.6:
            continue                                   # harfin hemen çevresi açık zemin değil: çizim/doku, dokunulmaz
        m[lab == k] = 1
    if not m.any():
        return
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
    near = light & (m == 0)
    if near.sum() > 20:
        sub[m.astype(bool)] = np.median(sub[near].reshape(-1, 3), axis=0).astype(sub.dtype)
    elif defer is not None:
        defer(arr, (x0, y0), m)
    else:
        sub[:] = cv2.inpaint(np.ascontiguousarray(sub), m, 4, cv2.INPAINT_TELEA)


def _open_bubble_poly(arr, r):
    """Balon bulucunun kaçırdığı beyaz balon (ör. panel kenarına yaslanmış, bir kenarı dikenli balon):
    yazıyı saran beyaz alan ince boşluklardan ayrılarak bulunur; normalize çokgen (0-1000) ya da None.
    Yalnızca yazı kutusunun büyük kısmı tek parça beyaz bir alanın içindeyse balon sayılır."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = clean.to_px(r["box"], W, H)
    bw, bh = x1 - x0, y1 - y0
    if bw < 10 or bh < 10:
        return None
    p = max(bw, bh)
    a0, b0, a1, b1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    g = cv2.cvtColor(arr[b0:b1, a0:a1], cv2.COLOR_RGB2GRAY)
    light = (g > 200).astype(np.uint8)
    bx0, by0, bx1, by1 = x0 - a0, y0 - b0, x1 - a0, y1 - b0
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - light, connectivity=8)
    full = light.copy()
    for j in range(1, n):                          # kutunun içindeki koyu parçalar (harfler) beyaz alana katılır
        X, Y, w_, h_, _a = st[j]
        if X >= bx0 - 4 and Y >= by0 - 4 and X + w_ <= bx1 + 4 and Y + h_ <= by1 + 4:
            full[lab == j] = 1
    unit = max(1.0, min(W, H) / 1500)
    for e in sorted({max(2, int(round(unit * f))) for f in (1.5, 3, 4.5, 6)}):
        # balonu sayfa boşluğuna bağlayan ince açıklıklar giderek daha kalın aşındırmayla kesilir
        ker = np.ones((2 * e + 1, 2 * e + 1), np.uint8)
        fe = cv2.erode(full, ker)
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(fe, connectivity=4)
        ids = np.bincount(lab2[by0:by1, bx0:bx1].ravel(), minlength=n2)
        ids[0] = 0
        k = int(ids.argmax())
        if k == 0 or ids[k] < 0.45 * bw * bh:
            return None
        X, Y, w_, h_, area = st2[k]
        if X <= 0 or Y <= 0 or X + w_ >= g.shape[1] or Y + h_ >= g.shape[0]:
            continue                               # pencereden taşıyor: büyük beyaz zemine bağlı
        if area > 0.12 * W * H or w_ > 3 * bw or h_ > 3 * bh:
            continue
        break
    else:
        return None
    # yazının çevresindeki ince beyaz hare (başlık, dış konturlu efekt yazısı) balon değildir: balonun
    # içinde harflerden bağımsız geniş beyaz boşluk olmalı
    rr = max(3, int(round(min(W, H) * 0.01)))
    wide = cv2.erode(((lab2 == k) & (light > 0)).astype(np.uint8), np.ones((2 * rr + 1, 2 * rr + 1), np.uint8))
    if int(wide.sum()) < 0.04 * bw * bh:
        return None
    comp = cv2.dilate((lab2 == k).astype(np.uint8), ker)
    # balon kenarına değen kalın harfler: ince kenar çizgisi açma (opening) ile ayrılır; çevresinin çoğu
    # balonun içi olan harf gövdeleri balona katılır (kenar çizgisinin dışı balon değildir, katılmaz)
    kk = max(5, int(round(min(W, H) * 0.01))) | 1
    thick = cv2.morphologyEx(1 - light, cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8))
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    for j in range(1, n_):
        X_, Y_, w2, h2, _a = st_[j]
        if not (X_ >= bx0 - 4 and Y_ >= by0 - 4 and X_ + w2 <= bx1 + 4 and Y_ + h2 <= by1 + 4 and h2 < 0.6 * bh):
            continue
        cj = (lab_ == j).astype(np.uint8)
        rg = (cv2.dilate(cj, np.ones((2 * kk + 1, 2 * kk + 1), np.uint8)) > 0) & (cj == 0)
        if rg.any() and comp[rg].mean() >= 0.7:
            comp[cv2.dilate(cj, np.ones((3, 3), np.uint8)) > 0] = 1
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [c], -1, 1, -1)
    ring = filled.astype(bool) & ~cv2.dilate(full, ker).astype(bool)   # balonun içinde kalan yazı dışı koyu alan
    if ring.sum() > 0.08 * filled.sum():
        return None                                # içi beyaz değil (çizim): dokunulmaz
    c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2) + np.array([a0, b0])
    if len(c) < 3:
        return None
    return [[int(round(px * 1000 / W)), int(round(py * 1000 / H))] for px, py in c]



def _thin_lines(g, bmask):
    """Balon maskesi içindeki uzun, ince, düz (yatay/dikey) koyu çizgiler: panel çerçevesi. Harf gövdeleri
    kalın olduğu için seçilmez. Koruma maskesi (biraz genişletilmiş) döner."""
    x, y, w, h = cv2.boundingRect(bmask.astype(np.uint8))
    out = np.zeros(g.shape, bool)
    if w < 8 or h < 8:
        return out
    p = 6
    X0, Y0 = max(0, x - p), max(0, y - p)
    X1, Y1 = min(g.shape[1], x + w + p), min(g.shape[0], y + h + p)
    dark = (g[Y0:Y1, X0:X1] < 140).astype(np.uint8)
    thin = max(4, int(0.006 * max(g.shape)))
    keep = np.zeros_like(dark)
    for k in ((max(30, int(0.35 * h)), 1), (1, max(30, int(0.35 * w)))):
        op = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones(k, np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
        for j in range(1, n):
            cw, ch = st[j, 2], st[j, 3]
            if (k[1] == 1 and cw <= thin) or (k[0] == 1 and ch <= thin):
                keep[lab == j] = 1
    if keep.any():
        keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))
    out[Y0:Y1, X0:X1] = keep > 0
    return out


def _sweep_ghosts(arr, regs):
    """Silinmiş yazının beyaz zeminde kalan soluk gri kenar izleri ("hayalet" harf çerçevesi): koyu bir çizgiye
    bitişik olmayan ve çevresi neredeyse tamamen beyaz olan açık gri pikseller zemin rengine boyanır.
    Taramalı (gri) zemin ve çizimlerin kenarları korunur (çevreleri beyaz değil ya da koyu çizgiye bitişik)."""
    H, W = arr.shape[:2]
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    for r in regs:
        meas = r.get("meas") or {}
        bg = meas.get("bg") or [255, 255, 255]
        if not meas.get("flat", True) or min(bg) < 245:
            continue
        x0, y0, x1, y1 = clean.to_px(r.get("clean_box") or r["box"], W, H)
        px, py = int((x1 - x0) * 0.25) + 8, int((y1 - y0) * 0.25) + 8
        X0, Y0, X1, Y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
        sub = g[Y0:Y1, X0:X1]
        if sub.size < 100:
            continue
        white = (sub >= 253).astype(np.float32)
        wfrac = cv2.blur(white, (21, 21))
        near_dark = cv2.dilate((sub < 150).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ghost = (sub >= 160) & (sub < 253) & ~near_dark & (wfrac >= 0.45)
        if ghost.any():
            arr[Y0:Y1, X0:X1][ghost] = np.array(bg, np.uint8)
            g[Y0:Y1, X0:X1][ghost] = int(np.mean(bg))

def _wipe_vertical_bubble(arr, r, bmask, tmask=None):
    """Dikenli ince balon (beyaz iç): balonun içindeki koyu her şey (harfler) balon rengine boyanır.
    Balon kenarı (diken çizgileri) maskenin dışında kaldığı için korunur."""
    H, W = arr.shape[:2]
    e = max(2, int(0.02 * min(W, H) * 0.3))
    inner = cv2.erode(bmask.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)).astype(bool)
    if inner.sum() < 50:
        return None
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    light = inner & (g > 200)
    if light.sum() < 0.3 * inner.sum():
        return None                                   # içi beyaz değil: normal silme kullanılır
    wb = bool(r.get("wbubble"))
    # açık gri harf dolgusu/kenarı da (iz kalmasın; 200 sınırında silinen harflerin gri kenarları "hayalet" bırakıyordu)
    ink = inner & (g <= (240 if wb else 232))
    hs = []
    if r.get("wbubble"):
        bx0, by0, bx1, by1 = clean.to_px(r["box"], W, H)
        nn, _, sst, _ = cv2.connectedComponentsWithStats(ink[by0:by1, bx0:bx1].astype(np.uint8), connectivity=8)
        hs = [sst[j, 3] for j in range(1, nn) if sst[j, 4] >= 30 and sst[j, 3] >= 0.05 * (by1 - by0)]
    ink = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7) if wb else (5, 5), np.uint8)).astype(bool) & inner
    if wb and tmask is not None and tmask.shape == g.shape:
        # balon kenarına yapışık harfler (maskenin dışında kalan parçaları): yazı bulucunun maskesiyle,
        # yalnızca yazı kutusunda ve balonun hemen yanında silinir
        bx0, by0, bx1, by1 = clean.to_px(r["box"], W, H)
        hull = np.zeros(g.shape, np.uint8)
        cs, _ = cv2.findContours(bmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            cv2.drawContours(hull, [cv2.convexHull(max(cs, key=cv2.contourArea))], -1, 1, -1)
        near = cv2.erode(hull, np.ones((2 * e + 7, 2 * e + 7), np.uint8)).astype(bool)   # dış kenar çizgisine dokunulmaz
        extra = np.zeros_like(ink)
        extra[by0:by1, bx0:bx1] = (tmask[by0:by1, bx0:bx1] > 0) & (g[by0:by1, bx0:bx1] <= 225) & near[by0:by1, bx0:bx1]
        ink |= cv2.dilate(extra.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & near
    if wb:                                            # beyaz balon: yazı kutusundaki balon içi tamamen zemin rengine
        bx0, by0, bx1, by1 = clean.to_px(r["box"], W, H)
        boxm = np.zeros_like(ink)
        boxm[by0:by1, bx0:bx1] = True
        ink |= inner & boxm
    # Balon şekli panel çerçevesine taşmışsa (ör. dikey yazının yanındaki panel kenarı) ince düz çizgiler silinmez
    try:
        ink &= ~_thin_lines(g, bmask)
    except Exception:
        pass
    bg = np.median(arr[light], axis=0).astype(np.uint8)
    arr[ink] = bg
    x0, y0, x1, y1 = clean.to_px(r["box"], W, H)
    n = max(1, sum(1 for c in str(r.get("src", "")) if c.isalnum()))
    th = 0.72 * (y1 - y0) / n
    if r.get("wbubble") and hs:                       # çok satırlı yazı: harf boyu harflerin kendisinden ölçülür
        th = float(np.median(hs))
    return dict(flat=True, bg=bg.tolist(), ink=[0, 0, 0], text_h=th, weight=0.3)


def _same_text(r):
    """Çeviri orijinalin aynısıysa (ünlem/bağırış: "HYA! AAA AH!" -> "HYA! AAAAH!") yazıya hiç dokunulmaz:
    silip aynısını yeniden yazmak orijinal çizimi bozmaktan başka bir şey yapmaz."""
    import unicodedata
    def norm(t):
        t = unicodedata.normalize("NFKD", str(t or "").replace("İ", "I").replace("ı", "i")).upper()
        return "".join(c for c in t if c.isalnum())
    a, b = norm(r.get("src")), norm(r.get("tr"))
    return bool(a) and a == b


def _absorb_leftovers(analysis, all_regs, credit, shape):
    """Aynı balonda çevrilmeden kalan parça (ör. "YES! IT" + "WORKED!": Gemini cümlenin tamamını ilk parçaya
    yazıp ikinciyi boş ya da aynen döndürür) hem silinsin hem de çeviri balonun tamamına ortalansın diye
    çevrilen parçanın kutusuna katılır. Dönüş: geri alınacak (bölge, anahtar, eski değer) listesi."""
    H, W = shape[:2]
    act = set(map(id, all_regs)) | set(map(id, credit))
    rest = [r for r in analysis.get("regions", []) if id(r) not in act and r.get("box") and str(r.get("src", "")).strip()
            and not r.get("credit") and not r.get("missing") and (r.get("skip") or _same_text(r))]
    undo = []
    if not rest or not all_regs:
        return undo
    def cen(b):
        return ((b[1] + b[3]) / 2, (b[0] + b[2]) / 2)        # (x, y) 0..1000
    for r2 in rest:
        b2 = r2["box"]
        cx, cy = cen(b2)
        best = None
        for r1 in all_regs:
            b1 = r1.get("box")
            if not b1:
                continue
            ok = False
            poly = r1.get("bubble")
            if poly:
                try:
                    pts = np.array([[x * W / 1000, y * H / 1000] for x, y in poly], np.float32)
                    ok = cv2.pointPolygonTest(pts, (cx * W / 1000, cy * H / 1000), False) >= 0
                except Exception:
                    ok = False
            # balon bulunamadıysa birleştirme yapılmaz: yakındaki efekt yazısı (SFX) yanlışlıkla silinmesin
            if ok:
                d = abs(cen(b1)[0] - cx) + abs(cen(b1)[1] - cy)
                if best is None or d < best[0]:
                    best = (d, r1)
        if best is None:
            continue
        r1 = best[1]
        for key in ("box", "clean_box"):
            if key == "clean_box" and not r1.get("clean_box"):
                continue
            old = r1[key]
            undo.append((r1, key, list(old)))
            r1[key] = [min(old[0], b2[0]), min(old[1], b2[1]), max(old[2], b2[2]), max(old[3], b2[3])]
    return undo


def _wipe_leftover_text(arr, r, bmask):
    """Beyaz balonun içinde, bölgenin kendi yazısı silindikten sonra hâlâ duran harf boyutlu mürekkep
    (OCR'ın ayrı okuyup çevirmediği ya da hiç bulamadığı parça, ör. "WORKED!") silinir. Bölgenin kutusu
    bu parçaları da kapsayacak şekilde büyütülür ki çeviri balonun tamamına ortalansın.
    Dönüş: eski kutu (değiştiyse) ya da None."""
    meas = r.get("meas") or {}
    th = float(meas.get("text_h") or 0)
    if not meas.get("flat") or th < 4 or bmask is None:
        return None
    H, W = arr.shape[:2]
    k = max(4, int(0.35 * th))
    inner = cv2.erode(bmask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    if inner.sum() < 100:
        return None
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if (inner & (g > 200)).sum() < 0.6 * inner.sum():
        return None                                    # içi beyaz değil (çizim/tram): dokunulmaz
    ink = (inner & (g < 120)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    letters = []
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if a < 0.04 * th * th:
            continue                                   # toz/nokta: önemsiz
        if h > 2.5 * th or w > 3.0 * th:
            return None                                # balonda çizim var (yüz, ikon, büyük şekil): hiçbir şeye dokunulmaz
        if 0.45 * th <= h <= 1.7 * th and w <= 2.2 * th:
            letters.append(j)
        elif h >= 0.25 * th:
            return None                                # harfe benzemeyen orta boy şekil (kalp, nota, ter damlası): dokunulmaz
    # Yalnızca yazı satırı gibi dizilen parçalar silinir: aynı hizada, yan yana en az 3 harf.
    # Tek başına duran şekiller (ör. göz, yıldız) satır oluşturmadığı için silinmez.
    cy = {j: st[j, 1] + st[j, 3] / 2 for j in letters}
    rows = []
    for j in sorted(letters, key=lambda j: st[j, 0]):
        for row in rows:
            last = row[-1]
            if abs(cy[j] - cy[last]) <= 0.45 * th and st[j, 0] - (st[last, 0] + st[last, 2]) <= 0.9 * th:
                row.append(j)
                break
        else:
            rows.append([j])
    good = [row for row in rows if len(row) >= 3]
    if not good:
        return None
    for row in good:
        keep[row] = True
    # satırın hemen altındaki/üstündeki tek işaret ("!", "?") da o yazının parçası sayılır
    ry0 = min(st[j, 1] for row in good for j in row)
    ry1 = max(st[j, 1] + st[j, 3] for row in good for j in row)
    rx0 = min(st[j, 0] for row in good for j in row)
    rx1 = max(st[j, 0] + st[j, 2] for row in good for j in row)
    for j in letters:
        if not keep[j] and rx0 <= st[j, 0] + st[j, 2] / 2 <= rx1 and \
                ry0 - 1.6 * th <= st[j, 1] + st[j, 3] / 2 <= ry1 + 1.6 * th and st[j, 2] <= 0.8 * th:
            keep[j] = True
    m = keep[lab]
    ys, xs = np.nonzero(m)
    bg = np.array(meas.get("bg") or [255, 255, 255], np.uint8)
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & inner
    arr[m] = bg
    old = list(r["box"])
    y0, x0, y1, x1 = old
    r["box"] = [min(y0, ys.min() * 1000 / H), min(x0, xs.min() * 1000 / W),
                max(y1, (ys.max() + 1) * 1000 / H), max(x1, (xs.max() + 1) * 1000 / W)]
    return old


def _own_part(b, box, others):
    """b: yazının balon maskesi, box: yazının piksel kutusu, others: sayfadaki diğer (çevrilen) yazıların
    piksel kutuları. Birbirine değen zincir balonlar tek beyaz alan sayılabilir ya da bir balonda iki ayrı
    yazı olabilir; o zaman balonun tamamı bu yazıya verilir ve yazı ya küçücük kalır ya da öbür yazının
    üstüne biner. Maskede başka yazı da varsa yalnızca bu yazının payı döndürülür: önce balonun
    boyunlarından (girintilerinden) ayrılır, olmazsa her nokta en yakın yazıya verilir. Ayrılamazsa None."""
    H, W = b.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]

    def cen_in(m, bx):
        cx, cy = int((bx[0] + bx[2]) / 2), int((bx[1] + bx[3]) / 2)
        return 0 <= cy < H and 0 <= cx < W and bool(m[cy, cx])
    inside = [bx for bx in others if cen_in(b, bx)]
    if not inside:
        return b
    tb = np.zeros((H, W), bool)
    tb[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    own = float((tb & (b > 0)).sum())
    if own <= 0:
        return None
    try:
        lobes = typeset.split_lobes(b, [(x0, y0, x1, y1)] + [tuple(int(v) for v in bx) for bx in inside],
                                    max_lobes=min(6, len(inside) + 1))
    except Exception:
        lobes = None
    if lobes:
        L = max((t[0] for t in lobes), key=lambda m: float((tb & (m > 0)).sum()))
        if float((tb & (L > 0)).sum()) >= 0.6 * own and not any(cen_in(L, bx) for bx in inside):
            return L.astype(np.uint8)
    # en yakın yazıya göre bölüştürme (yalnızca balonun çevresinde hesaplanır)
    bx_, by_, bw_, bh_ = cv2.boundingRect((b > 0).astype(np.uint8))
    sub = (b[by_:by_ + bh_, bx_:bx_ + bw_] > 0)

    def seed(bxs):
        m = np.ones((bh_, bw_), np.uint8)
        for a0, b0, a1, b1 in bxs:
            m[max(0, int(b0) - by_):max(0, int(b1) - by_), max(0, int(a0) - bx_):max(0, int(a1) - bx_)] = 0
        return cv2.distanceTransform(m, cv2.DIST_L2, 3)
    part = (sub & (seed([(x0, y0, x1, y1)]) <= seed(inside))).astype(np.uint8)
    n, lab = cv2.connectedComponents(part, connectivity=4)
    if n < 2:
        return None
    t_sub = tb[by_:by_ + bh_, bx_:bx_ + bw_]
    cnt = np.bincount(lab[t_sub & (part > 0)].ravel(), minlength=n)
    cnt[0] = 0
    k = int(cnt.argmax())
    if cnt[k] < 0.6 * own:
        return None
    out = np.zeros((H, W), np.uint8)
    out[by_:by_ + bh_, bx_:bx_ + bw_] = (lab == k)
    return out


def _bubble_mismatch(arr, r, bmask):
    """Yazı koyu zeminde (siyah anlatı kutusu, beyaz yazı) ama eşleşen "balon" beyaz bir alan (çoğu zaman
    kutunun içinde durduğu panel): bu balon yanlıştır. Kullanılırsa çeviri beyaz zemine beyaz yazılır."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = clean.to_px(r["box"], W, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return False
    g = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    if float(np.median(g)) >= 100:
        return False
    bg = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)[bmask.astype(bool)]
    return bg.size > 0 and float(np.median(bg)) > 190


def _ink_mask_nobubble(arr, box_px, meas):
    """Balonsuz yazı için silme maskesi: kutunun içindeki harf boyutlu mürekkep parçaları (genişletilmiş).
    Çizimin tamamı değil yalnızca harfler (ve dış konturları) modelle yeniden çizilir; böylece göğüs/yüz gibi
    çizimin üstünde bulanık leke kalmaz. Harf bulunamazsa None."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = box_px
    gray = cv2.cvtColor(np.ascontiguousarray(arr[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY).astype(np.int16)
    h, w = gray.shape
    if h < 6 or w < 6:
        return None
    th = float((meas or {}).get("text_h") or 0) or max(6.0, min(h, w) * 0.25)
    ink = (meas or {}).get("ink") or [0, 0, 0]
    ink_lum = 0.3 * ink[0] + 0.59 * ink[1] + 0.11 * ink[2]
    m = (gray < 80) if ink_lum < 128 else (gray > 175)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        bx, by, bw, bh, a = st[i]
        if a < 4 or bh > 2.6 * th or bw > 4.0 * th or bh < 0.25 * th:
            continue                                   # çizim çizgisi / tram noktası
        keep[i] = True
    if not keep.any():
        return None
    mk = keep[lab].astype(np.uint8)
    if mk.mean() > 0.45:                               # kutunun yarısı "harf": koyu çizim, güvenilmez
        return None
    k = max(3, min(int(th * 0.35), 14))                # dış kontur / gölge payı (büyük yazıda leke büyümesin)
    mk = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = mk
    return full


def _straddle_mask(arr, box_px, inside_mask, text_h=None):
    """Balonun (inside_mask) kenarına binen harflerin balon DIŞINDA kalan kısımları (sayfa boyutlu maske ya da None).
    Kutudaki harf boyutlu koyu parçalardan, bir kısmı balonun içinde olanlar seçilir; yarı saydam balonda
    tramın/saçın üstüne taşan harf parçaları ("ALL." gibi) böylece silinmeden kalmaz."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box_px]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    th = float(text_h or 0) or max(6.0, min(x1 - x0, y1 - y0) * 0.2)
    g = cv2.cvtColor(np.ascontiguousarray(arr[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    dk = (g < 80).astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    mb = np.asarray(inside_mask, bool)[y0:y1, x0:x1]
    sp = np.zeros(dk.shape, bool)
    halo_k = np.ones((7, 7), np.uint8)
    hh, ww = dk.shape
    for i in range(1, n_):
        bx, by, bw, bh, a_ = st_[i]
        if a_ < 4 or bh > 2.6 * th or bw > 4.0 * th or bh < 0.12 * th:
            continue
        comp = lab_ == i
        inside = float((comp & mb).sum()) / a_
        if 0.1 <= inside < 0.98 and bh >= 0.25 * th:
            sp |= comp & ~mb
        elif inside < 0.1 and a_ >= 8:
            # balonun tamamen dışında, beyaz dış konturlu koyu harf (tram/saç üstündeki yazı devamı)
            X0_, Y0_ = max(0, bx - 4), max(0, by - 4)
            X1_, Y1_ = min(ww, bx + bw + 4), min(hh, by + bh + 4)
            own = comp[Y0_:Y1_, X0_:X1_].astype(np.uint8)
            halo = (cv2.dilate(own, halo_k) > 0) & (own == 0)
            if halo.any() and float((g[Y0_:Y1_, X0_:X1_][halo] > 195).mean()) >= 0.42:
                sp |= comp
    if not sp.any():
        return None
    k = max(3, int(th * 0.22))                         # beyaz dış kontur da silinsin
    sp = cv2.dilate(sp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    out = np.zeros((H, W), np.uint8)
    out[y0:y1, x0:x1] = sp & (~mb).astype(np.uint8)
    return out if out.any() else None


def _erase_full(arr, r, bmask, inpaint, meas=None):
    """clean_box'ın tamamını siler.
    Balon varsa: balonun içiyle sınırlı (düz balonda modelsiz, zemin rengiyle boyanır: gri/yarı saydam
    balonda model leke bırakıyordu). Balon yoksa: dikdörtgenin tamamı değil, yalnızca harf parçaları silinir;
    harf bulunamazsa ve alan büyükse hiçbir şey yapılmaz (çizimde leke bırakmaktansa normal silme kullanılır)."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = clean.to_px(r.get("clean_box") or r["box"], W, H)
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    meas = meas or {}
    if bmask is not None:
        m = np.zeros((H, W), np.uint8)
        m[y0:y1, x0:x1] = 1
        e = max(1, int(min(x1 - x0, y1 - y0) * 0.015))
        inner = cv2.erode(np.asarray(bmask, np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8))
        m &= (inner > 0).astype(np.uint8)
        if not m.any():
            return False
        # Balon maskesinin dışına taşan harfler (yarı saydam balonda tramın üstüne binen "ALL." gibi)
        spill = _straddle_mask(arr, (x0, y0, x1, y1), m, meas.get("text_h"))
        if meas.get("flat"):
            arr[m.astype(bool)] = np.array(meas.get("bg") or [255, 255, 255], np.uint8)
            if spill is not None and spill.any():
                _inpaint_mask(arr, spill, inpaint)
            return True
        if spill is not None and spill.any():
            m = (m | spill).astype(np.uint8)
    else:
        g_box = cv2.cvtColor(np.ascontiguousarray(arr[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
        m = None
        if float((g_box > 225).mean()) < 0.45:
            # Çizim/tram üstündeki yazı: dikdörtgenin tamamı modelle yeniden çizilirse leke kalıyordu
            m = _ink_mask_nobubble(arr, (x0, y0, x1, y1), meas)
        else:
            m = np.zeros((H, W), np.uint8)              # açık/beyaz zemin: kutunun tamamı güvenle silinir
            m[y0:y1, x0:x1] = 1
        if m is None:
            if (x1 - x0) * (y1 - y0) > 0.004 * W * H:
                return False
            m = np.zeros((H, W), np.uint8)
            m[y0:y1, x0:x1] = 1
    return _inpaint_mask(arr, m, inpaint)


def _inpaint_mask(arr, m, inpaint):
    """Sayfa boyutlu maskeyi (çevresiyle birlikte) model ya da OpenCV ile siler."""
    H, W = arr.shape[:2]
    ys, xs = np.nonzero(m)
    if not len(xs):
        return False
    mx0, my0, mx1, my1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    pad = max(8, int(0.15 * max(mx1 - mx0, my1 - my0)))
    X0, Y0, X1, Y1 = max(0, mx0 - pad), max(0, my0 - pad), min(W, mx1 + pad), min(H, my1 + pad)
    sub = m[Y0:Y1, X0:X1]
    if not sub.any():
        return False
    if inpaint is not None and inpaint(arr, (X0, Y0), sub):
        return True
    roi = arr[Y0:Y1, X0:X1]
    roi[:] = cv2.inpaint(np.ascontiguousarray(roi), sub, 4, cv2.INPAINT_TELEA)
    return True


def render_page(img, analysis, cfg, stop=None):
    """stop: threading.Event; Durdur'a basılınca kutular arasında hemen çıkılır (Stopped)."""
    arr = np.array(img.convert("RGB"))
    if analysis.get("bubbles_v") != bubbles.VERSION:
        for r in analysis.get("regions", []):
            if (r.get("link") is not None or r.get("rescued")) and r.get("bubble"):
                continue                               # ikili balonun parçası: OCR'nin bulduğu parça şekli korunur
            if not analysis.get("eco") or r.get("bubble"):
                r.pop("bubble", None)
        analysis["bubbles_v"] = bubbles.VERSION

    try:
        # Eski taramalar da düzelsin diye çizimde de bakılır: tireyle bölünmüş kelime ("SOME-" + "BODY HELP!")
        # tek bölge olur; çizimden okunmuş minik çöp yazı ("Oot") silinmez, çevrilmez.
        from . import ocr as _ocr
        _regs = analysis.get("regions", [])
        _ocr.merge_hyphen_splits(_regs, with_tr=True)
        for _r in _regs:
            if not _r.get("skip") and _ocr.is_ocr_junk(_r, _regs):
                _r["skip"] = True
                _r["junk"] = True
    except Exception:
        pass
    credit = []
    if cfg.get("remove_credits", True):
        from . import credits
        credits.mark(analysis.get("regions", []))   # eski taramalarda da çalışsın diye çizimde yeniden bakılır
        credit = [r for r in analysis.get("regions", []) if r.get("credit")]
    all_regs = [r for r in analysis.get("regions", [])
                if not r.get("skip") and not r.get("credit") and r.get("tr", "").strip() and not _same_text(r)]
    try:
        bubbles.attach(arr, all_regs)
    except Exception:
        pass
    for r in all_regs:                            # dikenli ince balon: OCR'ın bulduğu iç alan kullanılır
        if r.get("nobubble"):                     # denetim: balon dışı yazı (panel/tram/çizim üstü) balon sanılmasın
            r["bubble"] = None
            r.pop("wbubble", None)
            continue
        if r.get("vbubble") and not r.get("bubble"):
            r["bubble"] = r["vbubble"]
        elif not r.get("bubble"):
            try:
                ob = _open_bubble_poly(arr, r)
            except Exception:
                ob = None
            if ob:
                r["bubble"], r["wbubble"] = ob, True
    try:
        undo = _absorb_leftovers(analysis, all_regs, credit, arr.shape)
    except Exception:
        undo = []
    regs = [r for r in all_regs if active(r, cfg.get("translate_sfx"))]
    # Aynı balona düşen birden çok metin (eski kayıtlar): her biri balonun tamamına yazılırsa üst üste biner;
    # bu durumda her metin kendi kutusuna yazılır.
    seen = {}
    for r in regs:
        if r.get("bubble"):
            k = str(r["bubble"])
            seen[k] = seen.get(k, 0) + 1
    shared = {k for k, v in seen.items() if v > 1}
    # Balonda başka bir yazı daha varsa (zincir balon ya da aynı balonda iki yazı) her yazıya balonun
    # yalnızca kendi payı verilir; ayrılamazsa paylaşılan balonda eskisi gibi kendi kutusu kullanılır.
    Hp, Wp = arr.shape[:2]
    px_box = {id(r): clean.to_px(r["box"], Wp, Hp) for r in all_regs if r.get("box")}
    own_bm, parted = {}, set()
    for r in regs:
        if not r.get("bubble"):
            continue
        m = None
        try:
            m = bubbles.mask(arr.shape, r["bubble"])
            part = _own_part(m, px_box[id(r)], [v for k, v in px_box.items() if k != id(r)])
        except Exception:
            part = m if str(r["bubble"]) not in shared else None
        if part is not None and part is not m:
            parted.add(id(r))
        own_bm[id(r)] = part
    bm = lambda r: (own_bm.get(id(r)) if r.get("bubble") else None)

    inp_kind = cfg.get("inpaint", "opencv")
    has_ml_inp = False
    if inp_kind != "opencv":
        from . import models
        has_ml_inp = bool(models.get_inpaint_session(inp_kind))
    # Seçili silme modeli yüklenemez ya da bir yerde hata verirse OpenCV kullanılır; kullanıcıya
    # bildirmek için sayfa sonucuna not düşülür (pipeline günlüğe yazar).
    analysis.pop("inpaint_fallback", None)
    fb = dict(kind=inp_kind, n=0, err="")
    if inp_kind != "opencv" and not has_ml_inp and inp_kind not in _LOAD_WARNED:
        _LOAD_WARNED.add(inp_kind)                 # yüklenemedi uyarısı her sayfada tekrarlanmasın
        fb["err"] = models.inpaint_status(inp_kind)

    def check():
        if stop is not None and stop.is_set():
            from .gemini import Stopped
            raise Stopped()

    # Yazı bulucu model (isteğe bağlı, yavaş işlemcilerde dakikalar sürebilir): yalnızca açıksa çalışır.
    # Kapalıysa ya da sonuç yoksa modelsiz yöntem kullanılır (açık zemindeki harf boyutlu mürekkep).
    tmask = None
    if cfg.get("text_detector_model", False) and (regs or credit):
        try:
            from . import models
            tmask = models.text_mask(np.asarray(img.convert("RGB")))
        except Exception:
            tmask = None
    keep = [r["box"] for r in analysis.get("regions", []) if r not in regs and r not in credit and r.get("box")]
    zones_box = [False, None]                          # yalnızca balonsuz (b is None) metin varsa tembel hesaplanır

    def get_zones():
        if not zones_box[0]:
            zones_box[0] = True
            if tmask is None and cfg.get("erase_nearby", True) and (regs or credit):
                try:
                    from . import models
                    zones_box[1] = models.line_mask(np.asarray(img.convert("RGB")))
                except Exception:
                    zones_box[1] = None
        return zones_box[1]

    # Hız: model tabanlı silme (LaMa) her kutu için ayrı ayrı değil, sayfa sonunda yakın alanlar
    # birleştirilerek toplu çalıştırılır (aynı kalite, çok daha az model çağrısı).
    deferred = []

    def defer(im, org, m):
        if m is not None and m.any():
            deferred.append((org[0], org[1], m.astype(bool)))
        return True

    # Balonsuz kaydedilmiş metinler (ör. balon dışındaki bir parçayla birleşmiş replik): yazı içinde
    # bulunduğu balonun şekline göre dizilsin diye balon burada (silmeden önce) eşleştirilir.
    # Yalnızca dizgide kullanılır; silme alanı değişmez.
    tbm = {}
    loose = [r for r in regs if not r.get("bubble") and not r.get("nobubble")]
    if loose:
        try:
            Hh, Ww = arr.shape[:2]
            cands = bubbles.find(arr)
            try:                                       # çizgili (fırça darbeli) kenarlı balonlar
                cands += bubbles._find_hatched(arr, [clean.to_px(r["box"], Ww, Hh) for r in loose], cands)
            except Exception:
                pass
            centers = [((r["box"][1] + r["box"][3]) * Ww / 2000, (r["box"][0] + r["box"][2]) * Hh / 2000) for r in regs]
            for r in loose:
                x0, y0, x1, y1 = clean.to_px(r["box"], Ww, Hh)
                c = ((x0 + x1) / 2, (y0 + y1) / 2)
                best = None
                for b in cands:
                    poly = b["poly"].astype(np.int32)
                    tol = 0.25 * min(x1 - x0, y1 - y0)
                    if cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), True) < -tol:
                        continue
                    m = np.zeros((Hh, Ww), np.uint8)
                    cv2.fillPoly(m, [poly], 1)
                    if m[int(y0):int(y1), int(x0):int(x1)].mean() < 0.6:
                        continue
                    others = sum(cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0 for px, py in centers)
                    if others > 1:                         # balonda başka metin de var: yalnızca bu yazının payı
                        try:
                            m = _own_part(m, (x0, y0, x1, y1), [v for k, v in px_box.items() if k != id(r)])
                        except Exception:
                            m = None
                        if m is None:
                            continue
                    if best is None or float(m.sum()) < best[0]:
                        best = (float(m.sum()), m, bool(b.get("hatched")))
                if best is not None:
                    tbm[id(r)] = best[1:]
        except Exception:
            tbm = {}

    for r in credit:                              # künye: silinir, yerine yazı konmaz
        check()
        try:
            _erase_credit(arr, r["box"], defer if has_ml_inp else None)
        except Exception:
            pass
    for r in regs:                                # tireyle birleşmiş yazının balon dışında kalan parçası ("SOME-")
        for pb in r.get("parts") or ():
            try:
                poly = r.get("bubble")
                if poly and not isinstance(poly, str):
                    pts = np.array([[x * arr.shape[1] / 1000, y * arr.shape[0] / 1000] for x, y in poly], np.float32)
                    cx_, cy_ = (pb[1] + pb[3]) / 2 * arr.shape[1] / 1000, (pb[0] + pb[2]) / 2 * arr.shape[0] / 1000
                    if cv2.pointPolygonTest(pts, (float(cx_), float(cy_)), False) >= 0:
                        continue
                _erase_credit(arr, pb, defer if has_ml_inp else None)
            except Exception:
                pass
    for r in regs:
        check()
        inpaint = defer if has_ml_inp else None
        b = bm(r)
        if b is None and not r.get("bubble") and tbm.get(id(r), (None, False))[1]:
            b = tbm[id(r)][0]                      # çizgili balon: kenar darbeleri silinmesin
        if b is not None:
            try:
                if _bubble_mismatch(arr, r, b):    # koyu kutudaki yazıya beyaz panel balon sanılmış
                    if r.get("bubble"):
                        r["bubble"] = None
                    r.pop("wbubble", None)
                    tbm.pop(id(r), None)
                    b = None
            except Exception:
                pass
        if (r.get("vbubble") or r.get("wbubble")) and b is not None:
            sp_ = None
            if r.get("erase_full"):
                try:
                    e_ = max(2, int(0.02 * min(arr.shape[:2]) * 0.3))
                    inner_ = cv2.erode(np.asarray(b, np.uint8), np.ones((2 * e_ + 1, 2 * e_ + 1), np.uint8))
                    sp_ = _straddle_mask(arr, clean.to_px(r.get("clean_box") or r["box"], arr.shape[1], arr.shape[0]),
                                         inner_, (r.get("meas") or {}).get("text_h"))
                except Exception:
                    sp_ = None
            vm = _wipe_vertical_bubble(arr, r, b, tmask)
            if vm:
                r["meas"] = vm
                if sp_ is not None:
                    try:
                        _inpaint_mask(arr, sp_, inpaint)
                    except Exception:
                        pass
                continue
        if r.get("erase_full"):
            # Denetim: harf harf silme yazıyı bırakıyorsa (tram/çizim üstündeki yazı) silme kutusunun
            # tamamı modelle yeniden çizilir. Ölçüm (harf boyu, renk) sayfanın kopyası üzerinde yapılır.
            # Silme bitince normal yoldaki kalıntı temizliği (erase_nearby, _wipe_leftover_text) yine çalışır:
            # eskiden burada 'continue' ile atlanıyordu ve balon kenarına değen harfler kalıyordu.
            r["meas"] = clean.clean_region(arr.copy(), r.get("clean_box") or r["box"], b, None) or {}
            full_done = False
            try:
                full_done = bool(_erase_full(arr, r, b, inpaint, r["meas"]))
            except Exception:
                full_done = False
            if not full_done:
                r["meas"] = clean.clean_region(arr, r.get("clean_box") or r["box"], b, inpaint) or {}
        else:
            r["meas"] = clean.clean_region(arr, r.get("clean_box") or r["box"], b, inpaint) or {}
        if b is not None and r.get("spill_box"):
            try:
                _clean_spill(arr, r, b, inpaint)
            except Exception:
                pass
        if cfg.get("erase_nearby", True):
            try:
                z_ = get_zones() if b is None else None
                clean.erase_detected(arr, r.get("clean_box") or r["box"], tmask, r["meas"], b, inpaint, keep, z_)
            except Exception:
                pass
        if b is not None:
            try:
                old = _wipe_leftover_text(arr, r, b)
                if old is not None:
                    undo.append((r, "box", old))
            except Exception:
                pass
    if deferred:
        from . import models
        # Balonların birleşik maskesi: balon içindeki silmede ağır modeller (SD gibi, zemine yeni çizim
        # uydurabilen) kullanılmaz; ince/dikenli balonda bile yalnızca seçili silme modeli çalışır.
        bub_all = np.zeros(arr.shape[:2], bool)
        for r in all_regs:
            try:
                if r.get("bubble"):
                    bub_all |= bubbles.mask(arr.shape, r["bubble"]).astype(bool)
            except Exception:
                pass
        for t in tbm.values():
            try:
                bub_all |= t[0].astype(bool)
            except Exception:
                pass
        grouped = _group_masks(deferred, arr.shape[:2])
        model_tasks = []
        telea_tasks = []
        for org, m in grouped:
            if _needs_model(arr, org, m):
                model_tasks.append((org, m))
            else:
                telea_tasks.append((org, m))
        if model_tasks:
            check()
            try:
                oks = models.run_inpaint_batch(arr, model_tasks, kind=inp_kind)
            except Exception as e:
                oks = [False] * len(model_tasks)
                fb["err"] = fb["err"] or f"{e.__class__.__name__}: {e}"
            for (org, m), ok in zip(model_tasks, oks):
                if not ok:
                    fb["n"] += 1
                    fb["err"] = fb["err"] or models.inpaint_status(inp_kind)
                    telea_tasks.append((org, m))
        for org, m in telea_tasks:
            x0, y0 = org
            roi = arr[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
            roi[:] = cv2.inpaint(np.ascontiguousarray(roi), m.astype(np.uint8), 4, cv2.INPAINT_TELEA)

    try:
        _sweep_ghosts(arr, regs)
    except Exception:
        pass
    if fb["err"] or fb["n"]:
        analysis["inpaint_fallback"] = fb
    try:
        # Sayfa renkli mi? Siyah-beyaz sayfada yazılar hep tam siyah/beyaz dizilir (JPEG gürültüsünden gelen
        # gri ya da hafif renkli tonlar yazıların farklı renkte görünmesine yol açıyordu).
        sm = cv2.resize(np.asarray(img.convert("RGB")), (200, max(1, int(200 * arr.shape[0] / max(1, arr.shape[1])))),
                        interpolation=cv2.INTER_AREA).astype(np.int16)
        page_color = float(((sm.max(axis=2) - sm.min(axis=2)) > 40).mean()) > 0.03
    except Exception:
        page_color = True
    for r in regs:
        if isinstance(r.get("meas"), dict):
            r["meas"]["page_color"] = page_color
    out = Image.fromarray(arr)
    for r in regs:
        check()
        try:
            b, guess = bm(r), False
            if b is None and not r.get("bubble"):
                t = tbm.get(id(r))
                if t is not None:
                    b, guess = t[0], not t[1]      # çizgili balon kesin bulunur: tahmin sayılmaz
            r["overflow"] = bool(typeset.draw_region(out, r, cfg.get("font_map"), b, guess, split=id(r) not in parted))
        except Exception as e:
            r["overflow"] = True
            r["error"] = str(e)
    for r, key, old in reversed(undo):              # kayıtlı kutular değişmesin (her çizimde yeniden hesaplanır)
        r[key] = old
    return out