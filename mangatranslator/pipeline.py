"""Çeviri kuyruğu: 1) yerel OCR 2) metinleri toplu çeviri (az istek) 3) silme + dizgi.
Her aşamanın sonucu sayfa bazlı diske yazılır; durdurup kaldığı yerden devam edilebilir."""
import json, os, queue, re, threading, time
import numpy as np
from . import source, export, ocr
from .chapters import effective, fmt_num, sort_chapters, label as ch_label
from .gemini import Gemini, GeminiBusy, GeminiError, GeminiTimeout, Stopped, make_client
from .render import render_page


def atomic_write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(tmp, path)


def save_json(path, obj):
    atomic_write(path, json.dumps(obj, ensure_ascii=False))


def save_jpg(path, img, q):
    tmp = path.with_name(path.name + ".tmp")
    img.save(tmp, "JPEG", quality=q)
    os.replace(tmp, path)


def pending(r):
    """Henüz çevrilmemiş (ve 'çevirme' işaretlenmemiş) bölge."""
    return not str(r.get("tr", "")).strip() and not r.get("skip") and not r.get("credit")


def relevant_terms(glossary, texts):
    """Sözlükten yalnızca bu metinlerde geçen terimler (istek kısa kalır, 250 terim sınırına takılmaz)."""
    blob = " ".join(texts).lower()
    out = []
    for a, b in glossary:
        a = str(a).strip()
        if a and re.search(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", blob):
            out.append((a, b))
    return out


def snap_regions(img, regions):
    """Kutuları hizala: her kutuyu (ve silme alanını) sayfadaki gerçek yazıya oturtur."""
    from . import bubbles, clean
    arr = np.asarray(img.convert("RGB"))
    for r in regions:
        bm = bubbles.mask(arr.shape, r["bubble"]) if r.get("bubble") else None
        nb = clean.snap_box(arr, r["box"], bm)
        if bm is not None:
            # Yazının bir kısmı balonun dışına taşıyorsa ("...TO HER." balon kenarının altında) balona
            # oturtulan kutu o kısmı kaybeder; taşan kısım ayrıca silinsin diye ilk kutu saklanır.
            H, W = arr.shape[:2]
            y0, x0, y1, x1 = r["box"]
            px = (int(x0 * W / 1000), int(y0 * H / 1000), int(np.ceil(x1 * W / 1000)), int(np.ceil(y1 * H / 1000)))
            sub = bm[px[1]:px[3], px[0]:px[2]]
            if sub.size and float((sub == 0).mean()) > 0.03:
                r["spill_box"] = list(r["box"])
        r["box"], r["clean_box"] = nb, list(nb)


def fallback_note(a):
    """render_page seçili silme modelini kullanamadıysa günlüğe yazılacak kısa uyarı (yoksa boş)."""
    fb = a.pop("inpaint_fallback", None) if isinstance(a, dict) else None
    if not fb:
        return ""
    from . import models
    name = models.inpaint_label(fb.get("kind", "")).split(" (")[0]
    where = f"{fb['n']} yerde" if fb.get("n") else "bu sayfada"
    why = f" Sebep: {fb['err']}" if fb.get("err") else ""
    return f"Uyarı: {name} {where} çalışmadı, o kısımlar OpenCV ile silindi.{why}"


class Pipeline:
    def __init__(self, project, cfg, api_key, stop, log=print, progress=lambda *a: None, client=None):
        self.p, self.cfg, self.stop, self.log, self.progress = project, cfg, stop, log, progress
        self.client = client or make_client(cfg, api_key, stop, log)
        kind = cfg.get("inpaint", "opencv")
        if kind != "opencv":
            from . import models
            # Model burada YÜKLENMEZ (Başlat'a basınca pencere donmasın); ilk sayfada arka planda yüklenir.
            if not models.inpaint_ready(kind):
                log("Uyarı: " + models.inpaint_label(kind) + " seçili ama kullanılamıyor ("
                    + models.inpaint_status(kind) + "); OpenCV ile silinecek.")

    def ensure_text_detector(self):
        """Yazı bulucu model yoksa bir kez indirir (~95 MB). İnemezse uyarır, çeviri yine de sürer."""
        if not self.cfg.get("text_detector_model", False):
            return
        from . import models
        if models.text_det_ready():
            return
        self.log("Yazı bulucu model indiriliyor (~95 MB, yalnızca bir kez)...")
        last = [0]

        def prog(got, total):
            mb = got >> 20
            if mb - last[0] >= 10:
                last[0] = mb
                self.log(f"  {mb} / {total >> 20 if total else '?'} MB")
        try:
            models.download_text_det(prog, self.stop)
            self.log("Yazı bulucu model hazır.")
        except Exception as e:
            self.log(f"Uyarı: yazı bulucu model indirilemedi ({e}); yalnızca OCR kutuları silinecek.")

    def run(self, chapter_ids):
        self.ensure_text_detector()
        chs = sort_chapters([c for c in self.p.chapters() if c["id"] in set(chapter_ids)])
        total = sum(c["n_pages"] for c in chs)
        base = 0
        for ch in chs:
            if self.stop.is_set():
                break
            try:
                self.process(ch, base, total)
            except Stopped:
                self.p.update_chapter(ch["id"], status="durduruldu")
                self.log("İşlem kullanıcı tarafından durduruldu.")
                break
            except GeminiError as e:       # kalıcı hata (anahtar/model/kota): kuyruğu durdur
                self.p.update_chapter(ch["id"], status="hata")
                self.log(f"{'DURDU' if isinstance(e, GeminiBusy) else 'KRİTİK HATA'}: {e}")
                raise
            base += ch["n_pages"]
        return not self.stop.is_set()

    def _finish_status(self, cid, wd, n, failed_pages=0):
        """Bölüm durumunu sayfa dosyalarına bakarak yazar (çevrilemeyen balonlar 'kısmi' gösterilir)."""
        done = sum(1 for i in range(n) if (wd / f"p{i:04d}.jpg").exists())
        missing = 0
        for i in range(n):
            try:
                a = json.loads((wd / f"p{i:04d}.json").read_text(encoding="utf-8"))
                missing += sum(1 for r in a.get("regions", []) if pending(r))
            except Exception:
                pass
        parts = []
        if failed_pages:
            parts.append(f"{failed_pages} sayfa hatalı")
        if missing:
            parts.append(f"{missing} balon çevrilemedi")
        status = "çevrildi" if not parts and done == n else ("kısmi (" + ", ".join(parts) + ")" if parts else "kısmi")
        self.p.update_chapter(cid, done=done, failed=failed_pages, status=status)
        return done, missing, status

    def redraw(self, chapter_ids):
        """Kayıtlı çevirilerden (json) sayfaları yeniden çizer; API'ye istek atmaz, kota harcamaz."""
        chs = sort_chapters([c for c in self.p.chapters() if c["id"] in set(chapter_ids)])
        total = sum(c["n_pages"] for c in chs) or 1
        base, n_done = 0, 0
        for ch in chs:
            wd = self.p.work_dir(ch["id"])
            label = f"{ch_label(ch)} {fmt_num(effective(ch))}"
            self.log(f"[{label}] Yeniden çizim başlatıldı (API kotası kullanılmayacak)...")
            for i in range(ch["n_pages"]):
                if self.stop.is_set():
                    return False
                js = wd / f"p{i:04d}.json"
                self.progress(base + i, total, f"{label} — Sayfa {i + 1}/{ch['n_pages']}: Yazılar siliniyor ve Türkçe dizgi çiziliyor...")
                if not js.exists():
                    continue
                try:
                    a = json.loads(js.read_text(encoding="utf-8"))
                    img = source.load_page(ch, i, self.cfg.get("render_long_side", 2200))
                    out = render_page(img, a, self.cfg, self.stop)
                    note = fallback_note(a)
                    if note:
                        self.log(f"[{label}] Sayfa {i + 1}: {note}")
                    save_json(js, a)
                    save_jpg(wd / f"p{i:04d}.jpg", out, int(self.cfg.get("jpeg_quality", 90)))
                    n_done += 1
                except Stopped:
                    return False
                except Exception as e:
                    self.log(f"[{label}] Sayfa {i + 1} çizilemedi: {e}")
            if ch["status"] not in ("bekliyor", "durduruldu", "hata"):
                self._finish_status(ch["id"], wd, ch["n_pages"])
            if self.cfg.get("auto_export", True) and any((wd / f"p{i:04d}.jpg").exists() for i in range(ch["n_pages"])):
                self.progress(base + ch["n_pages"], total, f"{label} — PDF dosyası oluşturuluyor...")
                export.export_all(self.p, self.p.chapter(ch["id"]), self.cfg)
            base += ch["n_pages"]
        self.log(f"Tamamlandı: {n_done} sayfa yeniden çizildi.")
        return True

    def _backfill_credits(self, ch, i, path, jpg, cfg):
        """Eski kodla taranmış sayfada künye satırı (balon dışı küçük yazı) kayıtta yoktur: sayfa bir kez
        yalnızca RapidOCR ile okunup künye bölgeleri eklenir; bulunursa sayfa yeniden çizilir."""
        try:
            a = json.loads(path.read_text(encoding="utf-8"))
            if a.get("credits_v") or a.get("color_skipped"):
                return
            from . import credits, models
            img = source.load_page(ch, i, cfg.get("render_long_side", 2200))
            rgb = np.asarray(img.convert("RGB"))
            H, W = rgb.shape[:2]
            regs = a.get("regions", [])
            credits.mark(regs)
            new = credits.regions_from_lines(models.rapid_lines(rgb) or [], W, H, regs)
            regs += new
            a["regions"], a["credits_v"] = regs, 1
            save_json(path, a)
            if new or any(r.get("credit") for r in regs):
                self.log(f"  • Sayfa {i + 1}: künye bulundu, silinecek.")
                if jpg.exists():
                    jpg.unlink()
        except Exception as e:
            self.log(f"  ! Sayfa {i + 1}: künye taraması yapılamadı ({e.__class__.__name__}: {e})")

    def _translate_split(self, todo, gl, ctx, free):
        """Paketi tek istekte çevirir. Kullanıcı isteği: yanıt gecikse de paket ikiye bölünmez
        (her parça ayrı istek harcar); hata olursa o paket atlanır, sonraki çalıştırmada yeniden denenir."""
        links = getattr(self, "_links", {})
        bub = {k: links[k] for k, _ in todo if k in links}
        if bub:
            return self.client.translate_texts(todo, gl, ctx, free_ids=free, bubbles=bub)
        return self.client.translate_texts(todo, gl, ctx, free_ids=free)

    def translate_regions(self, regions_by_page, ctx=()):
        """regions_by_page: [(sayfa_no, [bölge, ...])]. Bekleyen bölgeleri çevirir, sonuçları bölgelere yazar.

        Gemini'nin bilerek boş döndürdüğü metin (gürültü/filigran) 'çevirme' olarak işaretlenir.
        Yanıtta hiç olmayan metinler bir kez daha istenir; yine gelmezse bekleyen kalır
        (sonraki çalıştırmada yeniden denenir, Metinler ekranında 'ÇEVRİLEMEDİ' görünür).
        Dönüş: (değişen sayfa numaraları, çevrilemeyen bölge sayısı, özet)."""
        items, ref = [], {}
        for i, regs in regions_by_page:
            for k, r in enumerate(regs):
                if pending(r):
                    key = f"{i}_{k}"
                    items.append((key, r.get("src", "")))
                    ref[key] = (i, r)
        if not items:
            return set(), 0, ""
        # İkili balonun parçaları (ocr: aynı "link") Gemini'ye aynı balonun devamı olarak bildirilir
        self._links = {key: f"{i}_{r['link']}" for key, (i, r) in ref.items() if r.get("link") is not None}
        glossary = [(a, b) for a, b, _ in self.p.glossary()]
        changed, summary, todo = set(), "", items
        for attempt in range(2):
            gl = relevant_terms(glossary, [t for _, t in todo])
            free = {key for key, _ in todo if ref[key][1].get("free")}
            out, terms, summ = self._translate_split(todo, gl, list(ctx)[-3:], free)
            summary = summary or summ
            for en, tr in terms:
                self.p.add_auto_term(en, tr)
            missing = []
            for key, txt in todo:
                i, r = ref[key]
                if key in out:
                    try:
                        from .typeset import fix_typos
                        out[key] = fix_typos(out[key]) if out[key] else out[key]
                    except Exception:
                        pass
                    r["tr"] = out[key]
                    r["skip"] = not out[key]
                    r.pop("missing", None)
                    changed.add(i)
                else:
                    missing.append((key, txt))
            todo = missing
            if not todo:
                break
            if attempt == 0:
                self.log(f"  ! {len(todo)} metin yanıtta yoktu, yeniden isteniyor...")
        for key, _ in todo:
            i, r = ref[key]
            r["missing"] = True
            changed.add(i)
        if self.cfg.get("proofread", False):
            self._proofread(ref, glossary, list(ctx)[-3:])
        return changed, len(todo), summary

    def _proofread_split(self, items, gl, ctx):
        return self.client.proofread(items, gl, ctx)      # bölünmeden tek istek

    def _proofread(self, ref, glossary, ctx):
        """İkinci tur: çevirileri İngilizceleriyle birlikte yeniden gönderip yalnızca hatalı olanları düzelttirir
        (yanlış kişi/özne, eksik ya da eklenmiş anlam, uydurma kelime, yazım). Hata olursa ilk çeviri kalır."""
        items = [(key, r.get("src", ""), r["tr"]) for key, (i, r) in ref.items() if r.get("tr") and not r.get("missing")]
        if not items:
            return
        self.log(f"  Çeviri kontrol ediliyor ({len(items)} metin)...")
        try:
            fixes = self._proofread_split(items, relevant_terms(glossary, [t for _, t, _ in items]), ctx)
        except GeminiError as e:
            self.log(f"  ! Çeviri kontrolü yapılamadı, ilk çeviri kullanılıyor ({e}).")
            return
        n = 0
        for key, tr in fixes.items():
            i, r = ref[key]
            if tr and tr != r.get("tr"):
                if n < 40:
                    self.log(f"    düzeltildi: {r['tr']}  →  {tr}")
                r["tr"] = tr
                n += 1
        self.log(f"  Kontrol bitti: {n} çeviri düzeltildi." if n else "  Kontrol bitti: düzeltme gerekmedi.")

    def _start_text_masks(self, ch, n, failed, js, jp):
        """Çizilecek sayfaların yazı maskelerini ayrı iş parçacığında hesaplar (sonuç önbelleğe yazılır)."""
        if not self.cfg.get("text_detector_model", False):
            return None
        from . import models
        if not models.text_det_ready():
            return None
        pages = []
        for i in range(n):
            if i in failed or jp(i).exists() or not js(i).exists():
                continue
            try:
                a = json.loads(js(i).read_text(encoding="utf-8"))
            except Exception:
                continue
            if a.get("regions"):
                pages.append(i)
        if not pages:
            return None
        state = [0, len(pages)]
        side = self.cfg.get("render_long_side", 2200)

        def work():
            for i in pages:
                if self.stop.is_set():
                    return
                try:
                    img = source.load_page(ch, i, side)
                    models.text_mask(np.asarray(img.convert("RGB")))
                except Exception as e:
                    self.log(f"  ! Yazı bulucu sayfa {i + 1}: {e}")
                state[0] += 1
        t = threading.Thread(target=work, name="yazi-bulucu", daemon=True)
        t.start()
        return t, state

    def _prefetch_pages(self, ch, indices, side):
        """Sonraki sayfayı arka planda diskten okuyup boyutlandırır; CPU/ONNX mevcut sayfayı işlerken I/O bekletmez."""
        if not indices:
            return
        q = queue.Queue(maxsize=2)
        stop_pf = threading.Event()

        def loader():
            for idx in indices:
                if self.stop.is_set() or stop_pf.is_set():
                    break
                try:
                    item = (idx, source.load_page(ch, idx, side), None)
                except Exception as e:
                    item = (idx, None, e)
                while not (self.stop.is_set() or stop_pf.is_set()):
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            # Bitiş işareti: okuyan taraf gitmişse (kuyruk dolu) iş parçacığı sonsuza dek beklemesin
            while not stop_pf.is_set():
                try:
                    q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    continue

        threading.Thread(target=loader, name="sayfa-onyukleme", daemon=True).start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop_pf.set()
        # Yükleyici "Durdur" yüzünden erken bittiyse döngü sessizce bitmesin (yarım bölüm dışa aktarılmasın)
        if self.stop.is_set():
            raise Stopped()

    def _start_stage3_prep(self, ch, n, failed, js, jp):
        """Aşama 2'de bulut çevirisi (Antigravity/Gemini) yanıtı beklenirken boşta duran yerel CPU'yu değerlendirir:
        silme modelini belleğe yükler ve balonsuz metin içeren sayfaların satır maskesini önceden hazırlar."""
        stop_prep = threading.Event()
        side = self.cfg.get("render_long_side", 2200)
        inp_kind = self.cfg.get("inpaint", "opencv")
        want_zones = bool(self.cfg.get("erase_nearby", True)) and not bool(self.cfg.get("text_detector_model", False))

        def work():
            if os.name == "nt":
                try:
                    import ctypes
                    ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -1)
                except Exception:
                    pass
            # Bulut/Antigravity CLI alt sürecinin ilk açılışı CPU'da sıkışmasın diye kısa başlangıç gecikmesi
            if stop_prep.wait(2.5) or self.stop.is_set():
                return
            from . import models
            if inp_kind != "opencv":
                try:
                    models.get_inpaint_session(inp_kind)
                except Exception:
                    pass
            if not want_zones:
                return
            for i in range(n):
                if self.stop.is_set() or stop_prep.is_set():
                    return
                if i in failed or not js(i).exists():
                    continue
                try:
                    a = json.loads(js(i).read_text(encoding="utf-8"))
                except Exception:
                    continue
                regs = a.get("regions", [])
                if not any(not r.get("bubble") and not r.get("credit") and not r.get("skip") for r in regs):
                    continue
                try:
                    img = source.load_page(ch, i, side)
                    models.line_mask(np.asarray(img.convert("RGB")))
                except Exception:
                    pass
                if stop_prep.wait(0.15):
                    return

        t = threading.Thread(target=work, name="asama3-onhazirlik", daemon=True)
        t.start()
        return stop_prep, t

    def process(self, ch, base, total):
        """1) yerel OCR (API yok) 2) metinleri toplu çevir (az istek) 3) çiz."""
        p, cfg = self.p, self.cfg
        wd = p.work_dir(ch["id"])
        n = source.page_count(ch["src"], ch["kind"])
        if n != ch["n_pages"]:
            p.update_chapter(ch["id"], n_pages=n)
            ch["n_pages"] = n
        p.update_chapter(ch["id"], status="çevriliyor")
        label = f"{ch_label(ch)} {fmt_num(effective(ch))}"
        failed = set()
        js = lambda i: wd / f"p{i:04d}.json"
        jp = lambda i: wd / f"p{i:04d}.jpg"
        prog = lambda k, txt: self.progress(base + int(n * k / 3), total, f"{label} — {txt}")
        side = cfg.get("render_long_side", 2200)

        self.log(f"[{label}] Çeviri başlatıldı ({n} sayfa). Aşama 1/3: Yerel OCR metin taraması...")

        # 1) OCR (sonraki sayfa arka planda ön-yüklemeli)
        ocr_todo = []
        for i in range(n):
            if self.stop.is_set():
                raise Stopped()
            if js(i).exists():
                if cfg.get("remove_credits", True):
                    self._backfill_credits(ch, i, js(i), jp(i), cfg)
            else:
                ocr_todo.append(i)

        for i, img, load_err in (self._prefetch_pages(ch, ocr_todo, side) if ocr_todo else ()):
            if self.stop.is_set():
                raise Stopped()
            prog(i / max(1, n), f"[1/3 OCR] Sayfa {i + 1}/{n} taranıyor (metinler ve balonlar bulunuyor)...")
            try:
                if load_err is not None:
                    raise load_err
                if ocr.is_skipped_color_page(img):
                    save_json(js(i), dict(summary="", new_terms=[], regions=[], eco=True, color_skipped=True))
                    self.log(f"  • Sayfa {i + 1}/{n}: renkli sayfa, şimdilik çevrilmiyor (orijinal haliyle kalır).")
                    continue
                self.log(f"  … Sayfa {i + 1}/{n}: OCR çalışıyor (ilk sayfada modeller yüklenir, 1-2 dk sürebilir)...")
                ocr.TEXT_DET = bool(cfg.get("text_detector_model", False))   # kaçan yazılar yazı bulucuyla aranır
                regs = ocr.detect(img, cfg.get("tesseract_path", ""), cfg.get("rtl", True), cfg.get("ocr_engine", "auto"))
                if cfg.get("text_snap", True):
                    snap_regions(img, regs)
                if cfg.get("remove_credits", True):
                    from . import credits
                    credits.mark(regs)          # çevirmen/harflendirici künyesi: Gemini'ye gitmez, yalnızca silinir
                save_json(js(i), dict(summary="", new_terms=[], regions=regs, eco=True, credits_v=1,
                                         dropped=list(ocr.last_dropped)))
                self.log(f"  • Sayfa {i + 1}/{n}: OCR tamamlandı ({len(regs)} metin bölgesi bulundu).")
                if not getattr(self, "_ocr_named", False):
                    self._ocr_named = True
                    from . import models as _m
                    if _m._rapid and cfg.get("ocr_engine", "auto") != "tesseract":
                        self.log(f"  (OCR motoru: RapidOCR, {_m.rapid_kind()})")
                    elif _m._rapid is False or cfg.get("ocr_engine", "auto") == "tesseract":
                        self.log("  (OCR motoru: Tesseract)")
            except ocr.OCRError as e:
                raise GeminiError(str(e), permanent=True)
            except Exception as e:
                failed.add(i)
                self.log(f"  ! Sayfa {i + 1} OCR hatası: {e}")
            if self.stop.is_set():
                raise Stopped()

        # Yazı bulucu ve 3. aşama ön-hazırlığı, çeviri yanıtı beklenirken arka planda sayfaları hazırlar
        pre = self._start_text_masks(ch, n, failed, js, jp)
        prep_stop, _prep_thr = self._start_stage3_prep(ch, n, failed, js, jp)

        # 2) Toplu çeviri
        pend = []
        for i in range(n):
            if i in failed or not js(i).exists():
                continue
            a = json.loads(js(i).read_text(encoding="utf-8"))
            if any(pending(r) for r in a["regions"]):
                pend.append((i, a))

        limit, ctx, batches, cur, cnt = int(cfg.get("eco_batch", 0) or 0), [], [], [], 0
        if limit <= 0:
            limit = 10 ** 9     # 0 = sınırsız: bölümün tamamı tek istekte
        for i, a in pend:
            k = sum(1 for r in a["regions"] if pending(r))
            if cur and cnt + k > limit:
                batches.append(cur)
                cur, cnt = [], 0
            cur.append((i, a))
            cnt += k
        if cur:
            batches.append(cur)

        pname = getattr(self.client, "provider_label", "Gemini")
        if batches:
            self.log(f"[{label}] Aşama 2/3: Metinler {pname} üzerinden çevriliyor ({len(batches)} paket)...")
        else:
            self.log(f"[{label}] Aşama 2/3: Çevrilecek yeni metin yok, çizime geçiliyor.")

        for bi, batch in enumerate(batches):
            if self.stop.is_set():
                raise Stopped()
            n_items = sum(1 for _, a in batch for r in a["regions"] if pending(r))
            p_start, p_end = batch[0][0] + 1, batch[-1][0] + 1
            prog(1 + bi / max(1, len(batches)), f"[2/3 {pname} Çeviri] Paket {bi + 1}/{len(batches)} (Sayfa {p_start}-{p_end}, {n_items} balon) çevriliyor...")
            self.log(f"  • Paket {bi + 1}/{len(batches)} (Sayfa {p_start}-{p_end}, {n_items} metin) {pname}'de çevriliyor...")
            try:
                changed, n_miss, summ = self.translate_regions([(i, a["regions"]) for i, a in batch], ctx)
            except GeminiError as e:
                if e.permanent:
                    raise
                for i, _ in batch:
                    failed.add(i)
                self.log(f"  ! Paket {bi + 1} atlandı: {e}")
                continue
            if summ:
                ctx.append(summ)
            if n_miss:
                self.log(f"  ! Paket {bi + 1}: {n_miss} metin çevrilemedi; orijinal kalacak, sonraki çalıştırmada yeniden denenecek.")
            for i, a in batch:
                save_json(js(i), a)
                if i in changed and jp(i).exists():
                    jp(i).unlink()          # yeni çeviri geldi: sayfa yeniden çizilsin

        # 3) Çizim (Temizleme + Dizgi — sonraki sayfa ön-yüklemeli)
        prep_stop.set()
        self.log(f"[{label}] Aşama 3/3: Orijinal yazılar siliniyor ve Türkçe metinler yerleştiriliyor...")
        if pre is not None and pre[0].is_alive():
            self.log(f"  … Yazı bulucu sayfaları hazırlıyor ({pre[1][0]}/{pre[1][1]})...")
            shown = pre[1][0]
            while pre[0].is_alive():
                if self.stop.is_set():
                    raise Stopped()
                pre[0].join(0.5)
                if pre[1][0] != shown:
                    shown = pre[1][0]
                    prog(2, f"[3/3] Yazı bulucu: sayfa {shown}/{pre[1][1]} hazırlandı...")
        render_todo = [i for i in range(n) if i not in failed and not jp(i).exists() and js(i).exists()]
        for i, img, load_err in (self._prefetch_pages(ch, render_todo, side) if render_todo else ()):
            if self.stop.is_set():
                raise Stopped()
            prog(2 + i / max(1, n), f"[3/3 Temizleme ve Dizgi] Sayfa {i + 1}/{n}: Yazılar siliniyor ve Türkçe yerleştiriliyor...")
            try:
                if load_err is not None:
                    raise load_err
                a = json.loads(js(i).read_text(encoding="utf-8"))
                t0 = time.time()
                out = render_page(img, a, cfg, self.stop)
                note = fallback_note(a)
                save_json(js(i), a)
                save_jpg(jp(i), out, int(cfg.get("jpeg_quality", 90)))
                self.log(f"  • Sayfa {i + 1}/{n} çizildi ({time.time() - t0:.1f} sn).")
                if note:
                    self.log(f"  ! Sayfa {i + 1}: {note}")
            except Stopped:
                raise
            except Exception as e:
                failed.add(i)
                self.log(f"  ! Sayfa {i + 1} çizim hatası: {e}")

        try:
            from . import models as _m
            _ik = cfg.get("inpaint", "opencv")
            if _m._inp_sessions.get(_ik) and hasattr(_m, "inpaint_device"):
                self.log(f"  (Yazı silme modeli: {_m.inpaint_device(_ik)})")
        except Exception:
            pass
        if cfg.get("visual_qa", False):
            self._visual_qa_chapter(ch, wd, n, failed, label, base, total)
        if cfg.get("auto_export", True):
            prog(3, "Çıktı PDF/CBZ dosyası hazırlanıyor...")
            self.log(f"[{label}] PDF/CBZ çıktısı oluşturuluyor...")
            export.export_all(p, p.chapter(ch["id"]), cfg)
        done, missing, status = self._finish_status(ch["id"], wd, n, len(failed))
        extra = f", {missing} balon çevrilemedi" if missing else ""
        self.log(f"[{label}] Bölüm tamamlandı ({done}/{n} sayfa{extra}).")
        self.progress(base + n, total, f"{label} — Tamamlandı ({done}/{n} sayfa)")

    def _visual_qa_chapter(self, ch, wd, n, failed, label, base=0, total=None, rounds=None):
        """Üretilmiş sayfaları orijinal sayfalarla Antigravity üzerinden karşılaştırır; hata varsa düzeltip yeniden çizer."""
        from PIL import Image
        from .agent_qa import AntigravityVisualQA

        cfg = self.cfg
        qa = AntigravityVisualQA(cfg, self.stop, self.log)
        max_rounds = int(rounds if rounds is not None else cfg.get("visual_qa_rounds", 1) or 1)
        side = cfg.get("render_long_side", 2200)
        glossary = [(a, b) for a, b, _ in self.p.glossary()]
        tot = total or max(1, n)
        js = lambda i: wd / f"p{i:04d}.json"
        jp = lambda i: wd / f"p{i:04d}.jpg"

        pages = []
        for i in range(n):
            if i in failed or not js(i).exists() or not jp(i).exists():
                continue
            try:
                a = json.loads(js(i).read_text(encoding="utf-8"))
                if a.get("color_skipped"):
                    continue
                pages.append(i)
            except Exception:
                continue

        if not pages:
            self.log(f"[{label}] Görsel denetim için uygun sayfa bulunamadı.")
            return 0

        self.log(f"[{label}] Antigravity görsel denetim başlatıldı ({len(pages)} sayfa, en fazla {max_rounds} tur)...")
        fixed_pages = 0
        for idx_pos, i in enumerate(pages):
            if self.stop.is_set():
                raise Stopped()
            self.progress(base + idx_pos, tot, f"{label} — [Görsel Denetim] Sayfa {i + 1}/{n} orijinalle karşılaştırılıyor...")
            try:
                a = json.loads(js(i).read_text(encoding="utf-8"))
                orig = source.load_page(ch, i, side)
                with Image.open(jp(i)) as im:
                    rend = im.convert("RGB")
                t0 = time.time()
                out, n_ch, notes = qa.review_and_fix_page(
                    orig, rend, a, i + 1, glossary=glossary, max_rounds=max_rounds
                )
                dt = time.time() - t0
                if n_ch > 0:
                    note_fb = fallback_note(a)
                    save_json(js(i), a)
                    save_jpg(jp(i), out, int(cfg.get("jpeg_quality", 90)))
                    fixed_pages += 1
                    self.log(f"  ✔ Sayfa {i + 1}/{n}: {n_ch} düzeltme uygulandı ve yeniden çizildi ({dt:.1f} sn).")
                    for nt in notes[:10]:
                        self.log(f"      • {nt}")
                    if note_fb:
                        self.log(f"      ! {note_fb}")
                else:
                    msg = notes[0] if notes else "sorun bulunmadı"
                    self.log(f"  • Sayfa {i + 1}/{n}: temiz ({msg}, {dt:.1f} sn).")
            except Stopped:
                raise
            except GeminiError as e:
                if e.permanent:
                    raise
                self.log(f"  ! Sayfa {i + 1}/{n} görsel denetim atlandı: {e}")
            except Exception as e:
                self.log(f"  ! Sayfa {i + 1}/{n} görsel denetim hatası: {e}")

        self.log(f"[{label}] Görsel denetim tamamlandı: {fixed_pages}/{len(pages)} sayfada düzeltme yapıldı.")
        self.p.update_chapter(ch["id"], qa_at=int(time.time()))   # bölüm listesinde "Denetlendi" gösterilir
        return fixed_pages

    def targeted_fix(self, chapter_id, items):
        """Kullanıcının yazdığı sayfa + sorun listesini düzeltir. Yalnızca o sayfalar Antigravity'ye gösterilir,
        yalnızca anlatılan soruna bakılır ve yalnızca o sayfalar yeniden çizilir.
        items: [(sayfa_indeksi (0'dan), sorun_metni), ...]. Aynı sayfadaki birden fazla sorun tek seferde gönderilir."""
        from PIL import Image
        from .agent_qa import AntigravityVisualQA

        cfg = self.cfg
        ch = self.p.chapter(chapter_id)
        wd = self.p.work_dir(chapter_id)
        n = ch["n_pages"]
        label = f"{ch_label(ch)} {fmt_num(effective(ch))}"
        side = cfg.get("render_long_side", 2200)
        glossary = [(a, b) for a, b, _ in self.p.glossary()]
        qa = AntigravityVisualQA(cfg, self.stop, self.log)

        by_page = {}
        for i, txt in items:
            txt = str(txt or "").strip()
            if txt:
                by_page.setdefault(int(i), []).append(txt)
        pages = sorted(by_page)
        if not pages:
            self.log(f"[{label}] Düzeltilecek sayfa yok.")
            return 0

        self.log(f"[{label}] Hedefli düzeltme başladı ({len(pages)} sayfa: "
                 + ", ".join(str(i + 1) for i in pages) + ").")
        fixed = 0
        for pos, i in enumerate(pages):
            if self.stop.is_set():
                raise Stopped()
            js, jp = wd / f"p{i:04d}.json", wd / f"p{i:04d}.jpg"
            if not js.exists() or not jp.exists():
                self.log(f"  ! Sayfa {i + 1}: henüz çevrilmemiş, atlandı.")
                continue
            probs = by_page[i]
            focus = probs[0] if len(probs) == 1 else "\n".join(f"{k + 1}) {t}" for k, t in enumerate(probs))
            self.progress(pos, len(pages), f"{label} — Sayfa {i + 1}: anlattığınız sorun düzeltiliyor...")
            self.log(f"  → Sayfa {i + 1}: " + " | ".join(t[:80] for t in probs))
            try:
                a = json.loads(js.read_text(encoding="utf-8"))
                orig = source.load_page(ch, i, side)
                with Image.open(jp) as im:
                    rend = im.convert("RGB")
                t0 = time.time()
                out, n_ch, notes = qa.fix_reported_problem(orig, rend, a, i + 1, focus, glossary=glossary)
                dt = time.time() - t0
                if n_ch > 0:
                    save_json(js, a)
                    save_jpg(jp, out, int(cfg.get("jpeg_quality", 90)))
                    fixed += 1
                    self.log(f"  ✔ Sayfa {i + 1}: {n_ch} düzeltme yapıldı ve sayfa yeniden çizildi ({dt:.0f} sn).")
                else:
                    self.log(f"  • Sayfa {i + 1}: değişiklik yapılmadı ({dt:.0f} sn).")
                for nt in notes[:10]:
                    self.log(f"      • {nt}")
            except Stopped:
                raise
            except GeminiError as e:
                if e.permanent:
                    raise
                self.log(f"  ! Sayfa {i + 1} düzeltilemedi: {e}")
            except Exception as e:
                self.log(f"  ! Sayfa {i + 1} hatası: {e}")

        if fixed:
            self._finish_status(chapter_id, wd, n)
            if cfg.get("auto_export", True):
                self.progress(len(pages), len(pages), f"{label} — Güncellenmiş PDF/CBZ hazırlanıyor...")
                export.export_all(self.p, self.p.chapter(chapter_id), cfg)
        self.progress(len(pages), len(pages), f"Hedefli düzeltme bitti: {fixed}/{len(pages)} sayfa güncellendi.")
        self.log(f"[{label}] Hedefli düzeltme bitti: {fixed}/{len(pages)} sayfa güncellendi.")
        return fixed

    def review_chapters(self, chapter_ids, rounds=None):
        """Seçili bölümlerde Antigravity görsel denetim ve düzeltme çalıştırır.
        Henüz çevrilmemiş bölüm varsa önce normal çeviri + dizgi aşamasını çalıştırır."""
        chs = sort_chapters([c for c in self.p.chapters() if c["id"] in set(chapter_ids)])
        total = sum(c["n_pages"] for c in chs) or 1
        base = 0
        total_fixed = 0
        for ch in chs:
            if self.stop.is_set():
                break
            wd = self.p.work_dir(ch["id"])
            n = source.page_count(ch["src"], ch["kind"])
            if n != ch["n_pages"]:
                self.p.update_chapter(ch["id"], n_pages=n)
                ch["n_pages"] = n
            label = f"{ch_label(ch)} {fmt_num(effective(ch))}"
            has_rendered = any((wd / f"p{i:04d}.jpg").exists() and (wd / f"p{i:04d}.json").exists() for i in range(n))
            try:
                if not has_rendered:
                    self.log(f"[{label}] Bölüm henüz çevrilmemiş; önce OCR, çeviri ve dizgi çalıştırılıyor...")
                    prev_qa = self.cfg.get("visual_qa", False)
                    prev_r = self.cfg.get("visual_qa_rounds", 1)
                    try:
                        self.cfg = dict(self.cfg, visual_qa=True)
                        if rounds is not None:
                            self.cfg["visual_qa_rounds"] = int(rounds)
                        self.process(ch, base, total)
                    finally:
                        self.cfg = dict(self.cfg, visual_qa=prev_qa, visual_qa_rounds=prev_r)
                else:
                    fixed = self._visual_qa_chapter(ch, wd, n, set(), label, base, total, rounds=rounds)
                    total_fixed += fixed
                    if fixed > 0:
                        self._finish_status(ch["id"], wd, n)
                        if self.cfg.get("auto_export", True):
                            self.progress(base + n, total, f"{label} — Güncellenmiş PDF/CBZ oluşturuluyor...")
                            export.export_all(self.p, self.p.chapter(ch["id"]), self.cfg)
            except Stopped:
                self.log("Görsel denetim kullanıcı tarafından durduruldu.")
                return False
            except GeminiError as e:
                self.log(f"KRİTİK HATA (Görsel Denetim): {e}")
                raise
            base += n
        self.progress(total, total, f"Görsel denetim tamamlandı ({total_fixed} sayfa güncellendi).")
        return not self.stop.is_set()
