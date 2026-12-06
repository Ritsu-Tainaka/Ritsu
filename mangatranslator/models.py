"""Yerel ONNX modelleri (CPU): RapidOCR (yazı okuma) ve Manga-LaMa (yazı silme)."""
import hashlib
import os
import threading
import time
import numpy as np
from . import settings as S

MODEL_DIR = S.APP_DIR / "models"
INPAINT_MODELS = {
    "manga_lama": {
        "label": "Manga-LaMa (CPU ONNX, manga için ince ayarlı, ~207 MB)",
        "url": "https://huggingface.co/mayocream/lama-manga-onnx/resolve/main/lama-manga.onnx",
        "sha256": None,
        "file": MODEL_DIR / "lama_manga.onnx",
    },
    # AOT (manga-image-translator'ın manga ile eğittiği model) ve MI-GAN, uygulamanın giriş düzenine
    # (image 0..1, mask 1 = silinecek, çıkış 0..1; 512x512) çevrilmiş ONNX dosyaları. İndirme adresi yok:
    # dosyalar models klasörüne doğrudan konur.
    "aot": {
        "label": "AOT (manga için eğitilmiş, LaMa'dan ~2,5 kat hızlı, ~23 MB) — önerilen",
        "url": None,
        "sha256": None,
        "file": MODEL_DIR / "aot_manga.onnx",
    },
    "migan": {
        "label": "MI-GAN (en hızlı, koyu çizgili zeminde beyaz leke bırakabilir, ~13 MB)",
        "url": None,
        "sha256": None,
        "file": MODEL_DIR / "migan.onnx",
    },
}

TEXT_DET = {
    "label": "Yazı bulucu (comic-text-detector, CPU ONNX, ~95 MB)",
    "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
    "sha256": "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f",
    "file": MODEL_DIR / "comic_text_detector.onnx",
}
# Yalnızca yazı maskesi (seg) çıkışını hesaplayan, gereksiz dalları ayıklanmış sürüm (aynı sonuç, ~2 kat hızlı).
# Varsa bu kullanılır; yoksa tam model.
TEXT_DET_SEG = MODEL_DIR / "comic_text_detector_seg.onnx"
TEXT_DET_SIZE = 1024
TEXT_MASK_CACHE = S.APP_DIR / "cache" / "textmask"

_lock = threading.Lock()
_det_lock = threading.Lock()
_det = None
_det_err = ""
_mask_mem = {}
_rapid = None
_rapid_err = ""
_inp_sessions = {}
_inp_cpu_sessions = {}
_inp_errs = {}
_inp_failed = {}
_dml_ok = None
_dml_lock = threading.Lock()
_cpu_inp_lock = threading.Lock()
_line_mem = {}
_line_mem_lock = threading.Lock()
_dml_run_failed = {}     # kind -> hata: GPU'da çalışırken hata verdiyse bu oturumda o model hep CPU'da çalışır


def _mute_native():
    """C/C++ ve Python düzeyindeki ONNX/DirectML hata dökümlerini sessize alır."""
    import contextlib, io
    @contextlib.contextmanager
    def _cm():
        try:
            fd = 2
            saved = os.dup(fd)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, fd)
            os.close(devnull)
        except Exception:
            saved = None
        try:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
                yield
        finally:
            if saved is not None:
                try:
                    os.dup2(saved, 2)
                    os.close(saved)
                except Exception:
                    pass
    return _cm()


def _cpu_ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    # Arka plan iş parçacığının önceliği zaten düşürüldüğü için tüm çekirdekler kullanılır (2 çekirdekli CPU'da ~2.3x hız)
    so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 2))
    so.inter_op_num_threads = 1
    try:
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
        # Boştaki ONNX iş parçacıkları çekirdeği "dönerek" meşgul etmesin: arayüz ve GPU'yu besleyen iş parçacığı
        # (yazı silmede GPU ile CPU aynı anda çalışırken) işlemci bulabilsin.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    except Exception:
        pass
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_cpu_mem_arena = True
    so.enable_mem_pattern = True
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _dml_ort_session(path):
    """DirectML (GPU) destekleniyorsa GPU oturumu döndürür; eski kartlarda (Kepler SM 5.0 vb.) None döner."""
    global _dml_ok
    import onnxruntime as ort
    if _dml_ok is False or "DmlExecutionProvider" not in ort.get_available_providers():
        _dml_ok = False
        return None
    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_mem_pattern = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    try:
        with _mute_native():
            s = ort.InferenceSession(
                str(path),
                sess_options=so,
                providers=[("DmlExecutionProvider", {"device_id": 0})],
            )
        if "DmlExecutionProvider" in s.get_providers():
            _dml_ok = True
            return s
    except Exception:
        pass
    _dml_ok = False
    return None


def _ort_session(path):
    """Varsayılan (CPU) oturum. Tek parametreli kalmalı: Kaggle/Colab (colab_runner.py) bunu kendi CUDA
    oturumuyla değiştiriyor."""
    return _cpu_ort_session(path)


# ---------------------------------------------------------------- RapidOCR
def _pkg_ver(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "?"


_rapid_kind = None      # yüklenen RapidOCR: "yeni sürüm 3.10.0, PP-OCRv6" / "eski sürüm 1.4.4, PP-OCRv4"


RAPID_SIZE = os.environ.get("MT_RAPID_SIZE", "small")   # "small" ya da "medium" (daha büyük, daha dikkatli model)


# Kaggle/Colab (colab_runner.py) RapidOCR'ı CUDA ile bu yardımcılar üzerinden açar; masaüstü _make_rapid kullanır.
def _rapid_params(size=None):
    """RapidOCR(params=...) için model boyu ayarları. "small" için boş sözlük (paketin varsayılanı)."""
    size = (size or RAPID_SIZE or "small").lower()
    if size == "small":
        return {}
    from rapidocr import ModelType
    if size == "medium_okuma":
        return {"Rec.model_type": ModelType.MEDIUM}
    mt = {"tiny": ModelType.TINY, "medium": ModelType.MEDIUM}[size]
    return {"Det.model_type": mt, "Rec.model_type": mt}


_CUDA_KEY = "EngineConfig.onnxruntime.use_cuda"
_ALGO_KEY = "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"


def _load_rapid_models(eng):
    """Bulma ve okuma modellerini şimdi indirip yükler (sayfa ortasında hata çıkmasın)."""
    loaders = [getattr(eng, n, None) for n in ("_load_det_model", "_load_rec_model")]
    if all(callable(f) for f in loaders):
        for f in loaders:
            f()
    else:
        img = np.full((48, 320, 3), 255, np.uint8)
        eng(img, use_det=True, use_cls=False, use_rec=False)
        eng(img, use_det=False, use_cls=False, use_rec=True)


def _rapid_cpu_parts(eng):
    """GPU'da açılan modelleri sayfa boyunda bir kez çalıştırır. cuDNN bir katmanı çalıştıramazsa
    onnxruntime o modeli sessizce CPU'ya geçirir; CPU'ya düşenlerin adları döner ("det", "rec")."""
    import contextlib
    import io
    out = []
    for name, attr, shape in (("det", "text_det", (1, 3, 960, 672)), ("rec", "text_rec", (1, 3, 48, 320))):
        try:
            sess = getattr(getattr(eng, attr), "session")
            ort_sess = getattr(sess, "session")
            if "CUDAExecutionProvider" not in ort_sess.get_providers():
                out.append(name)
                continue
            x = np.zeros(shape, np.float32)
            with contextlib.redirect_stdout(io.StringIO()):     # onnxruntime'ın uzun hata dökümü gizlenir
                sess(x)
                if "CUDAExecutionProvider" not in ort_sess.get_providers():
                    out.append(name)
                    continue
                t0 = time.time()
                sess(x)                                           # ikinci çalıştırma: gerçek hız
            # cuDNN "Fallback mode"a düşen katmanlar GPU'da kalsa da CPU'dan yavaş çalışır
            if time.time() - t0 > 1.5:
                out.append(name)
        except Exception:
            pass                                                  # denetlenemezse olduğu gibi kullanılır
    return out


def _new_rapid(extra=None):
    """Yeni RapidOCR'ı RAPID_SIZE boyunda açar. Büyük model ilk kullanımda indiği için hemen yüklenir;
    inemezse/açılamazsa varsayılan (small) modele dönülür.
    GPU'da: medium bulma modelinin bir katmanı T4'te cuDNN'in varsayılan (HEURISTIC) yöntemiyle
    çalışmıyor ve CPU'ya düşüyor. O yüzden sırayla başka cuDNN yöntemleri denenir; GPU'da kalan seçilir.
    Dönüş: (motor, açıklama)."""
    from rapidocr import RapidOCR
    try:                                   # "The text detection result is empty" gibi zararsız uyarılar gizlenir
        import logging
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    except Exception:
        pass
    size = (RAPID_SIZE or "small").lower()
    base = dict(extra or {})
    if size == "small":
        return (RapidOCR(params=base) if base else RapidOCR()), "small"
    try:
        prm = {**base, **_rapid_params(size)}
        if not base.get(_CUDA_KEY):
            eng = RapidOCR(params=prm)
            _load_rapid_models(eng)
            return eng, size
        first = base.get(_ALGO_KEY, "HEURISTIC")
        # DEFAULT denenmez: T4'te katmanları cuDNN "Fallback mode"da (çok yavaş) çalıştırıyor.
        algos = [first] + [a for a in ("EXHAUSTIVE",) if a != first]
        eng, cpu = None, []
        for algo in algos:
            eng = None
            _quiet_ort()
            eng = RapidOCR(params={**prm, _ALGO_KEY: algo})
            with _mute_native():
                _load_rapid_models(eng)
                cpu = _rapid_cpu_parts(eng)
            if not cpu:
                return eng, size + ("" if algo == first else f", cuDNN {algo}")
            _say(f"  · RapidOCR {size}: cuDNN {algo} ile {'/'.join(cpu)} GPU'da çalışmadı, başka yöntem deneniyor.")
        for name in cpu:                  # GPU'da yavaş kalan model CPU'ya alınır (Fallback mode CPU'dan yavaş)
            try:
                getattr(eng, {"det": "text_det", "rec": "text_rec"}[name]).session.session.set_providers(
                    ["CPUExecutionProvider"])
            except Exception:
                pass
        _say(f"  ! RapidOCR {size}: {'/'.join(cpu)} modeli GPU'da çalışmıyor, o kısım CPU'da çalışacak (sonuç aynı, biraz yavaş).")
        return eng, f"{size}, {'/'.join(cpu)} CPU'da"
    except Exception as e:
        note = f"small ({size} açılamadı: {e.__class__.__name__}: {str(e)[:150]})"
        _say(f"  ! RapidOCR {size} modeli açılamadı ({e.__class__.__name__}); small kullanılıyor.")
        return (RapidOCR(params=base) if base else RapidOCR()), note


def _quiet_ort():
    """onnxruntime'ın her katman için bastığı uyarı satırlarını (W:onnxruntime ...) kapatır; hatalar görünür kalır."""
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
    except Exception:
        pass


def _say(msg):
    try:
        print(msg, flush=True)
    except Exception:
        pass

def _make_rapid():
    # Yeni RapidOCR (3.x, PP-OCRv6) kuruluysa o kullanılır: manga sayfalarında kelimeleri çok daha az
    # yanlış okur (bitişik/yanlış kelime oranı ~%9 yerine ~%3). Yoksa ya da açılamazsa eski rapidocr_onnxruntime.
    global _rapid_kind
    try:
        import cv2
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
    except Exception:
        pass
    n_thr = max(1, min(8, os.cpu_count() or 2))
    new_err = None
    try:
        from rapidocr import RapidOCR
        size = (RAPID_SIZE or "small").lower()
        params = {
            "EngineConfig.onnxruntime.intra_op_num_threads": n_thr,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        if size != "small":
            from rapidocr import ModelType
            mt = {"tiny": ModelType.TINY, "medium": ModelType.MEDIUM}[size]
            params["Det.model_type"] = mt
            params["Rec.model_type"] = mt
        eng = RapidOCR(params=params)
        _rapid_kind = f"yeni sürüm {_pkg_ver('rapidocr')}, PP-OCRv6 {size}"
        return eng
    except ImportError:
        pass
    except Exception as e:
        new_err = f"{e.__class__.__name__}: {e}"
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR()
    _rapid_kind = f"eski sürüm {_pkg_ver('rapidocr_onnxruntime')}, PP-OCRv4"
    if new_err:
        _rapid_kind += f"; yeni sürüm açılamadı: {new_err}"
    return eng


def rapid_kind():
    """Hangi RapidOCR'ın kullanıldığını (yüklendiyse) ya da kullanılacağını (yüklemeden) söyler."""
    if _rapid_kind:
        return _rapid_kind
    import importlib.util
    try:
        if importlib.util.find_spec("rapidocr") is not None:
            return f"yeni sürüm {_pkg_ver('rapidocr')}, PP-OCRv6"
        if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
            return f"eski sürüm {_pkg_ver('rapidocr_onnxruntime')}, PP-OCRv4"
    except Exception:
        pass
    return ""


def rapid():
    global _rapid, _rapid_err
    with _lock:
        if _rapid is None:
            try:
                _rapid = _make_rapid()
            except Exception as e:
                _rapid = False
                _rapid_err = f"{e.__class__.__name__}: {e}"
        return _rapid or None


def rapid_installed():
    """RapidOCR kurulu mu? Modeli YÜKLEMEZ (Ayarlar penceresi donmasın diye)."""
    import importlib.util
    try:
        return any(importlib.util.find_spec(m) is not None for m in ("rapidocr_onnxruntime", "rapidocr"))
    except Exception:
        return False


def rapid_status(load=False):
    """load=False: yalnızca kurulu mu bakar. Model yüklemek (onnxruntime) Python'u saniyelerce kilitleyip
    arayüzü dondurabildiği için Ayarlar ekranı yüklemeden kontrol eder; model ilk OCR'da yüklenir."""
    if load:
        rapid()
    if _rapid:
        return f"hazır ({rapid_kind()})"
    if _rapid is False:
        return f"kullanılamıyor ({_rapid_err or 'kurulu değil'})"
    return f"kurulu, {rapid_kind()} (ilk OCR'da yüklenecek)" if rapid_installed() else "kurulu değil"


def _parse_rapid(res):
    if res is None:
        return []
    if hasattr(res, "boxes"):
        if res.boxes is None or res.txts is None:
            return []
        scores = res.scores if res.scores is not None else [1.0] * len(res.txts)
        return [(np.asarray(b).tolist(), str(t), float(s)) for b, t, s in zip(res.boxes, res.txts, scores)]
    result = res[0] if isinstance(res, tuple) else res
    if not result:
        return []
    out = []
    for item in result:
        try:
            out.append((np.asarray(item[0]).tolist(), str(item[1]), float(item[2])))
        except (TypeError, ValueError, IndexError):
            continue
    return out


RAPID_MIN_SIDE = 1600       # bundan küçük sayfalar OCR için büyütülür


# Büyütülmüş sayfada (Çince/Japonca da bilen) RapidOCR bazı Latin harfleri benzer Asya karakterleriyle okur:
# "AーRA！" (AIRA!), "RーGエT！" (RIGHT!). İngilizce satırlarda bunlar Latin karşılıklarına çevrilir,
# karşılığı olmayanlar atılır (yoksa çeviriye de geçip fontta kutu olarak çıkıyorlardı).
_CJK_LIKE = {"ー": "I", "一": "I", "丨": "I", "工": "I", "エ": "H", "ノ": "A", "ソ": "A", "口": "O", "ロ": "O",
             "〇": "O", "レ": "U", "ん": "H", "し": "L", "ロ": "O"}


def _is_cjk(c):
    o = ord(c)
    return 0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFF66 <= o <= 0xFF9F


def fix_latin(txt):
    import unicodedata
    t = unicodedata.normalize("NFKC", txt)
    lat = sum(c.isascii() and c.isalpha() for c in t)
    cjk = sum(_is_cjk(c) for c in t)
    if not cjk or not lat or 2 * lat < cjk:            # Asya dilinde metin: dokunma
        return t
    out = []
    for i, c in enumerate(t):
        if not _is_cjk(c):
            out.append(c)
            continue
        prev = t[i - 1] if i else " "
        nxt = t[i + 1] if i + 1 < len(t) else " "
        if c in "ー一" and not (prev.isalpha() and nxt.isalpha()):
            out.append("-")                            # kelime sonunda/arasında: tire
        else:
            out.append(_CJK_LIKE.get(c, ""))
    return "".join(out)


def rapid_lines(rgb):
    eng = rapid()
    if eng is None:
        return None
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    # Düşük çözünürlüklü sayfalarda (ör. 784x1145) yazı bulucu sayfayı küçültüp çalıştığı için küçük
    # balonlardaki yazıyı hiç görmez ("I'LL DEAL WITH ITS TAIL!" atlanıyordu). Küçük sayfa büyütülür,
    # kutular sonra eski ölçeğe çevrilir.
    up = 1.0
    if max(bgr.shape[:2]) < RAPID_MIN_SIDE:
        import cv2
        up = min(2.0, 2400.0 / max(bgr.shape[:2]))
        bgr = cv2.resize(bgr, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    with _lock:
        try:
            res = eng(bgr, use_det=True, use_cls=False, use_rec=True)
        except TypeError:
            res = eng(bgr)
    lines = []
    for box, txt, score in _parse_rapid(res):
        txt = fix_latin(txt).strip()
        if not txt:
            continue
        xs = [p[0] / up for p in box]
        ys = [p[1] / up for p in box]
        conf = float(score) * 100 if score <= 1 else float(score)
        ang = 0.0
        try:                                       # satırın eğimi (üst kenar): tabela/levha yazıları eğik olur
            (ax, ay), (bx, by) = box[0], box[1]
            ang = float(np.degrees(np.arctan2(by - ay, bx - ax)))
        except Exception:
            pass
        lines.append(dict(
            angle=ang,
            t=txt,
            x0=float(min(xs)),
            y0=float(min(ys)),
            x1=float(max(xs)),
            y1=float(max(ys)),
            conf=conf,
        ))
    # İki satırlı kısa metin (ör. üstte "CAT", hemen altında "?!") tek kutuda yakalandığında RapidOCR'ın
    # tek satır okuyucusu alttaki noktalama satırını atlayabilir; mürekkep iki ayrı yatay şeride bölünüyorsa
    # alt ve üst şerit ayrı okunup birleştirilir.
    if len(lines) >= 2:
        hs_norm = sorted(l["y1"] - l["y0"] for l in lines if (l["x1"] - l["x0"]) >= 0.6 * (l["y1"] - l["y0"]))
        med_lh = float(np.median(hs_norm)) if hs_norm else float(np.median([l["y1"] - l["y0"] for l in lines]))
        H_img, W_img = rgb.shape[:2]
        for ln in lines:
            lh = ln["y1"] - ln["y0"]
            lw = ln["x1"] - ln["x0"]
            # tipik satır boyu, satırın kendisi hariç tutularak ölçülür (az satırlı sayfada iki satırlık kutu
            # medyanı kendine doğru çekip yakalanmasını engelliyordu: "A" + "CAT/?!" -> "?!" kayboluyordu)
            # Komşu satırlar (aynı balondaki üst/alt satır) varsa onların boyu esas alınır: sayfadaki iri yazılar
            # (bağırış, ses efekti) sayfa medyanını büyütüp küçük balondaki iki satırlık kutuyu gizliyordu.
            cxl = (ln["x0"] + ln["x1"]) / 2
            near = [l["y1"] - l["y0"] for l in lines if l is not ln
                    and (l["x1"] - l["x0"]) >= 0.6 * (l["y1"] - l["y0"])
                    and abs((l["x0"] + l["x1"]) / 2 - cxl) <= max(lw, l["x1"] - l["x0"])
                    and min(abs(l["y1"] - ln["y0"]), abs(ln["y1"] - l["y0"]),
                            abs((l["y0"] + l["y1"]) / 2 - (ln["y0"] + ln["y1"]) / 2)) <= 0.6 * lh]
            ref_lh = float(np.median(near)) if near else med_lh
            if not (1.75 * ref_lh <= lh <= 3.8 * ref_lh and lw >= 0.55 * lh):
                continue
            if len(ln["t"].split()) != 1 or ln["t"].endswith(("!", "?", ".")):
                continue
            bx0, by0 = max(0, int(ln["x0"])), max(0, int(ln["y0"]))
            bx1, by1 = min(W_img, int(np.ceil(ln["x1"]))), min(H_img, int(np.ceil(ln["y1"])))
            if bx1 - bx0 < 8 or by1 - by0 < 16:
                continue
            crop_bgr = np.ascontiguousarray(rgb[by0:by1, bx0:bx1, ::-1])
            gray_c = np.mean(crop_bgr, axis=2)
            if float(np.median(gray_c)) < 170:
                continue
            dark_c = gray_c < 150
            # Kutuya giren balon kenarı (boydan boya dikey çizgi) satır boşluğunu kapatmasın: o sütunlar sayılmaz
            border_cols = dark_c.mean(axis=0) > 0.6
            if border_cols.any():
                crop_bgr = crop_bgr.copy()
                crop_bgr[:, border_cols] = 255
                dark_c[:, border_cols] = False
            row_ink = dark_c.sum(axis=1)
            ch = by1 - by0
            mid0, mid1 = int(0.28 * ch), int(0.75 * ch)
            # en uzun boş satır dizisinin ortası kesilir (ünlem/soru işaretinin noktasıyla gövdesi arasındaki
            # tek satırlık boşluk satır arası sanılmasın)
            thr_ = max(2, int(0.05 * row_ink.max()))   # ince eğik çizgi/kenar artığı boş satır sayılır
            runs, start = [], None
            for rr in range(mid0, mid1 + 1):
                z_ = rr < mid1 and row_ink[rr] <= thr_
                if z_ and start is None:
                    start = rr
                elif not z_ and start is not None:
                    runs.append((start, rr))
                    start = None
            if not runs:
                continue
            r0_, r1_ = max(runs, key=lambda t: (t[1] - t[0], -abs((t[0] + t[1]) / 2 - ch / 2)))
            cut = (r0_ + r1_) // 2
            if row_ink[:cut].sum() < 12 or row_ink[cut + 1:].sum() < 8:
                continue
            top_b, bot_b = crop_bgr[:cut], crop_bgr[cut + 1:]
            hh = max(top_b.shape[0], bot_b.shape[0]) + 12
            c1 = np.full((hh, top_b.shape[1] + 12, 3), 255, np.uint8)
            c2 = np.full((hh, bot_b.shape[1] + 12, 3), 255, np.uint8)
            c1[(hh - top_b.shape[0]) // 2:(hh - top_b.shape[0]) // 2 + top_b.shape[0], 6:6 + top_b.shape[1]] = top_b
            c2[(hh - bot_b.shape[0]) // 2:(hh - bot_b.shape[0]) // 2 + bot_b.shape[0], 6:6 + bot_b.shape[1]] = bot_b
            t_comb, sc_comb = _rec_only(eng, np.hstack([c1, c2]))
            t_comb = fix_latin(t_comb).strip()
            if t_comb and len(t_comb) > len(ln["t"]) and sc_comb >= 0.65:
                ln["t"] = t_comb
    return lines



def _rec_only(eng, bgr):
    """RapidOCR'a yalnızca okuma yaptırır (yazı bulmadan): (metin, güven)."""
    with _lock:
        try:
            res = eng(bgr, use_det=False, use_cls=False, use_rec=True)
        except TypeError:
            return "", 0.0
        finally:
            try:                                       # bazı sürümler bu ayarı kalıcı yapıyor: geri al
                eng(np.full((32, 32, 3), 255, np.uint8), use_det=True, use_cls=False, use_rec=True)
            except Exception:
                pass
    txts = getattr(res, "txts", None)
    if txts is not None:
        sc = getattr(res, "scores", None) or [0.0]
        return (str(txts[0]) if txts else ""), float(sc[0]) if sc else 0.0
    r = res[0] if isinstance(res, tuple) else res
    try:
        return str(r[0][0]), float(r[0][1])
    except Exception:
        return "", 0.0


last_rescue = []          # son sayfada kurtarılan yazı alanları (piksel kutu); ocr bunları tek bölge yapar


def rescue_lines(rgb, words):
    """Yazı bulucu modelin (comic-text-detector) yazı bulduğu ama RapidOCR'ın hiç okumadığı yerler
    (dar, dikey dizilmiş satırlar: "ARE / YA / UNDER- / ESTI-..."): yer satır satır kesilip RapidOCR'a
    tek tek okutulur. Model hazır değilse ya da güvenilir okuma çıkmazsa boş döner.
    Dönüş: rapid_lines biçiminde satırlar."""
    import cv2
    import re
    last_rescue.clear()
    eng = rapid()
    if eng is None or not text_det_ready():
        return []
    m = text_mask(rgb)
    if m is None or not m.any():
        return []
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = cv2.dilate(m, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(k)
    centers = [((w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2) for w in words]
    boxes = [(w["x0"], w["y0"], w["x1"], w["y1"]) for w in words]
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 1500 or h < 40:
            continue
        # RapidOCR'ın zaten okuduğu yer: dokunma
        if any(x <= cx <= x + w and y <= cy <= y + h for cx, cy in centers):
            continue
        if any(min(x + w, b[2]) > max(x, b[0]) and min(y + h, b[3]) > max(y, b[1]) for b in boxes):
            continue
        comp = (lab[y:y + h, x:x + w] == i) & (m[y:y + h, x:x + w] > 0)
        ink = comp & (g[y:y + h, x:x + w] < 128)
        prof = ink.sum(1)
        rows = np.nonzero(prof > 0)[0]
        if not len(rows):
            continue
        spans, s0, pv = [], rows[0], rows[0]
        for r in rows[1:]:
            if r - pv > 1:
                spans.append((s0, pv))
                s0 = r
            pv = r
        spans.append((s0, pv))
        # Balon kenarına değen satırlar birbirine yapışır ("YA" + "UNDER-"): fazla uzun aralık en az
        # mürekkepli satırından bölünür.
        hs = sorted(b - a for a, b in spans if b - a >= 5)
        med = hs[len(hs) // 2] if hs else 0
        for _ in range(8):
            if not med:
                break
            j = next((j for j, (a, b) in enumerate(spans) if b - a > 1.6 * med), None)
            if j is None:
                break
            a0, a1 = spans[j]
            lo, hi = a0 + int(0.6 * med), a1 - int(0.6 * med)
            if hi <= lo:
                break
            cut = lo + int(np.argmin(prof[lo:hi + 1]))
            spans[j:j + 1] = [(a0, cut - 1), (cut + 1, a1)]
        lines = []
        for a0, a1 in spans:
            if a1 - a0 < 5:
                continue
            cols = np.nonzero(ink[a0:a1 + 1].sum(0) > 0)[0]
            lx0, lx1 = x + int(cols[0]), x + int(cols[-1]) + 1
            ly0, ly1 = y + int(a0), y + int(a1) + 1
            crop = rgb[max(0, ly0 - 3):ly1 + 3, max(0, lx0 - 4):lx1 + 4][:, :, ::-1]
            crop = cv2.resize(np.ascontiguousarray(crop), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            t, sc = _rec_only(eng, crop)
            t = re.sub(r"-[A-Za-z0-9]$", "-", fix_latin(t).strip())   # kenar dikeni harf sanılmış: "UNDER-S"
            if t:
                lines.append(dict(angle=0.0, t=t, x0=float(lx0), y0=float(ly0), x1=float(lx1), y1=float(ly1),
                                  conf=sc * 100 if sc <= 1 else sc, rescued=True))
        good = [l for l in lines if l["conf"] >= 85 and sum(c.isascii() and c.isalpha() for c in l["t"]) >= 2]
        letters = sum(c.isalpha() for l in lines for c in l["t"])
        if len(good) >= 2 and letters >= 6 and len(good) >= 0.6 * len(lines):
            keep = [l for l in lines if l["conf"] >= 50]
            out += keep
            last_rescue.append((min(l["x0"] for l in keep), min(l["y0"] for l in keep),
                                max(l["x1"] for l in keep), max(l["y1"] for l in keep)))
    return out


def _first_text(x):
    if isinstance(x, str):
        return x
    if hasattr(x, "txts") and x.txts:
        return str(x.txts[0])
    if isinstance(x, (list, tuple)):
        for it in x:
            t = _first_text(it)
            if t:
                return t
    return None


def rapid_rec(rgb):
    eng = rapid()
    if eng is None:
        return None
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    with _lock:
        try:
            res = eng(bgr, use_det=False, use_cls=False, use_rec=True)
        except Exception:
            return None
    if isinstance(res, tuple):
        res = res[0]
    t = _first_text(res)
    return t.strip() if t else None


# ---------------------------------------------------------------- Yazı Silme (Inpainting)
def inpaint_spec(kind):
    return INPAINT_MODELS.get(kind)


def inpaint_choices():
    out = [("opencv", "OpenCV — hızlı, ek indirme yok (düz beyaz balonlar için)")]
    out += [(k, v["label"]) for k, v in INPAINT_MODELS.items()]
    return out


def inpaint_label(kind):
    if kind == "opencv":
        return "OpenCV"
    spec = inpaint_spec(kind)
    return spec["label"] if spec else kind


def inpaint_ready(kind="manga_lama"):
    spec = inpaint_spec(kind)
    return bool(spec and spec["file"].exists() and spec["file"].stat().st_size > 1_000_000)


def download_inpaint(kind="manga_lama", progress=None, stop=None):
    spec = INPAINT_MODELS.get(kind)
    if not spec or not spec.get("url"):
        raise ValueError(f"Bu model otomatik indirilmez; dosyayı şu konuma koyun: {spec['file'] if spec else kind}")
    out = _download(spec, progress, stop)
    with _lock:
        _inp_sessions.pop(kind, None)
        _inp_errs.pop(kind, None)
        _inp_failed.pop(kind, None)
    return out


def _download(spec, progress=None, stop=None):
    import requests
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = spec["file"]
    tmp = target.with_suffix(".part")
    h = hashlib.sha256()
    with requests.get(spec["url"], stream=True, timeout=90) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if stop is not None and stop.is_set():
                    raise RuntimeError("İndirme durduruldu.")
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if progress:
                    progress(got, total)
    if got < 1_000_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("İndirilen model dosyası eksik veya bozuk.")
    if spec["sha256"] and h.hexdigest() != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("İndirilen model doğrulanamadı (SHA-256 uyuşmuyor).")
    os.replace(tmp, target)
    return target, h.hexdigest()


# ---------------------------------------------------------------- Yazı bulucu (piksel düzeyinde yazı maskesi)
def text_det_ready():
    f = TEXT_DET["file"]
    return f.exists() and f.stat().st_size > 50_000_000


def download_text_det(progress=None, stop=None):
    global _det, _det_err
    out = _download(TEXT_DET, progress, stop)
    with _det_lock:
        _det, _det_err = None, ""
    return out


def text_det_status():
    if _det:
        return "hazır"
    if _det is False:
        return f"kullanılamıyor ({_det_err})"
    return "indirildi (ilk sayfada yüklenir)" if text_det_ready() else "indirilmemiş (ilk çeviride otomatik iner)"


def _det_session():
    global _det, _det_err
    with _det_lock:
        if _det is None:
            if not text_det_ready():
                return None
            try:
                f = TEXT_DET_SEG if (TEXT_DET_SEG.exists() and TEXT_DET_SEG.stat().st_size > 30_000_000) else TEXT_DET["file"]
                _det = _ort_session(f)
            except Exception as e:
                _det, _det_err = False, f"{e.__class__.__name__}: {e}"
        return _det or None


def text_mask(rgb):
    """Sayfadaki TÜM yazıların piksel maskesi (uint8 0/1, sayfa boyutunda) ya da None.
    OCR'ın okuyamadığı süslü harfleri de bulur; silme alanını tamamlamak için kullanılır.
    Sonuç diskte önbelleğe alınır (düzenleyicide yeniden çizim hızlı olsun)."""
    import cv2
    key = hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest() + f"_{rgb.shape[1]}x{rgb.shape[0]}"
    if key in _mask_mem:
        return _mask_mem[key]
    path = TEXT_MASK_CACHE / f"{key}.png"
    if path.exists():
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == rgb.shape[:2]:
            m = (m > 127).astype(np.uint8)
            _remember(key, m)
            return m
    sess = _det_session()
    if sess is None:
        return None
    h, w = rgb.shape[:2]
    r = TEXT_DET_SIZE / max(h, w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    can = np.zeros((TEXT_DET_SIZE, TEXT_DET_SIZE, 3), np.uint8)
    can[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    x = can.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    names = [o.name for o in sess.get_outputs()]
    with _det_lock:
        outs = sess.run(["seg"] if "seg" in names else None, {sess.get_inputs()[0].name: x})
    seg = None
    for o in outs:
        if o.ndim == 4 and o.shape[1] == 1:
            seg = o[0, 0]
    if seg is None:
        return None
    prob = cv2.resize(seg[:nh, :nw].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = (prob > 0.3).astype(np.uint8)
    try:
        TEXT_MASK_CACHE.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), m * 255)
    except Exception:
        pass
    _remember(key, m)
    return m


# ---------------------------------------------------------------- Satır bulucu (RapidOCR'ın kendi modeli, ~5 MB)
_line = None
_line_lock = threading.Lock()


def _line_model_path():
    import importlib.util
    from pathlib import Path
    for pkg in ("rapidocr", "rapidocr_onnxruntime"):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        d = Path(list(spec.submodule_search_locations)[0]) / "models"
        c = sorted(d.glob("*det*.onnx")) if d.is_dir() else []
        if c:
            return c[0]
    return None


def line_mask(rgb, side=1536):
    """RapidOCR'ın yazı bulma modeliyle sayfadaki yazı şeritleri (uint8 0/1) ya da None.
    Sonuç bellekte önbelleğe alınır (2. aşamada arka planda hesaplandığında 3. aşamada 0 sn sürer)."""
    global _line
    import cv2
    key = hashlib.md5(np.ascontiguousarray(rgb[::4, ::4]).tobytes()).hexdigest() + f"_{rgb.shape[1]}x{rgb.shape[0]}"
    with _line_mem_lock:
        hit = _line_mem.get(key)
    if hit is not None:
        return np.unpackbits(hit[0])[:hit[1][0] * hit[1][1]].reshape(hit[1])
    with _line_lock:
        if _line is None:
            p = _line_model_path()
            try:
                _line = _ort_session(p) if p else False
            except Exception:
                _line = False
        sess = _line or None
    if sess is None:
        return None
    h, w = rgb.shape[:2]
    r = side / max(h, w)
    nh, nw = max(32, int(round(h * r / 32)) * 32), max(32, int(round(w * r / 32)) * 32)
    x = cv2.resize(np.ascontiguousarray(rgb[:, :, ::-1]), (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    with _line_lock:
        p = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    p = np.asarray(p).reshape(p.shape[-2], p.shape[-1])
    out = cv2.resize((p > 0.3).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    # Bit olarak sıkıştırılıp saklanır (sayfa başı ~0,4 MB): ön hazırlık uzun bölümün tüm sayfalarını tutabilsin
    with _line_mem_lock:
        while len(_line_mem) >= 64:
            _line_mem.pop(next(iter(_line_mem)))
        _line_mem[key] = (np.packbits(out.ravel()), out.shape)
    return out


def text_mask_cached(rgb):
    """Önbellekte var mı (modeli çalıştırmadan)."""
    key = hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest() + f"_{rgb.shape[1]}x{rgb.shape[0]}"
    return key in _mask_mem or (TEXT_MASK_CACHE / f"{key}.png").exists()


def _remember(key, m):
    if len(_mask_mem) >= 8:
        _mask_mem.pop(next(iter(_mask_mem)))
    _mask_mem[key] = m


def get_inpaint_session(kind="manga_lama"):
    spec = inpaint_spec(kind)
    if not spec:
        return None
    with _lock:
        if kind not in _inp_sessions:
            if not inpaint_ready(kind):
                _inp_errs[kind] = "model indirilmemiş"
                return None
            try:
                # Hafif modellerde (AOT / MI-GAN) DirectML destekli GPU varsa GPU oturumu açılır; yoksa tam çekirdek CPU
                s = _dml_ort_session(spec["file"]) if kind in ("aot", "migan") else None
                _inp_sessions[kind] = s or _ort_session(spec["file"])
            except Exception as e:
                _inp_sessions[kind] = False
                _inp_errs[kind] = f"{e.__class__.__name__}: {e}"
        return _inp_sessions[kind] or None


def get_cpu_inpaint_session(kind="manga_lama"):
    """GPU (DirectML) oturumu aktifken eşzamanlı görev paylaşımı için ikinci (CPU) oturumu döndürür."""
    spec = inpaint_spec(kind)
    if not spec or not inpaint_ready(kind):
        return None
    with _cpu_inp_lock:
        if kind not in _inp_cpu_sessions:
            try:
                _inp_cpu_sessions[kind] = _cpu_ort_session(spec["file"])
            except Exception:
                _inp_cpu_sessions[kind] = False
        return _inp_cpu_sessions[kind] or None


def _dim(d, default=512):
    return d if isinstance(d, int) and d > 0 else default


def _inpaint_profile(sess):
    inps = sess.get_inputs()
    if len(inps) == 1 and len(inps[0].shape) == 4 and inps[0].shape[1] == 4:
        return "rgbm"
    if len(inps) == 2:
        ms = [i for i in inps if "mask" in i.name.lower() or (len(i.shape) == 4 and i.shape[1] == 1)]
        if len(ms) == 1:
            im = [i for i in inps if i is not ms[0]][0]
            if len(im.shape) == 4 and im.shape[1] == 3:
                return "image_mask"
    return None


def inspect_inpaint(kind):
    sess = get_inpaint_session(kind)
    if sess is None:
        return "yüklenemedi: " + _inp_errs.get(kind, "bilinmiyor")
    ins = "; ".join(f"{i.name}{list(i.shape)}" for i in sess.get_inputs())
    outs = "; ".join(f"{o.name}{list(o.shape)}" for o in sess.get_outputs())
    prof = _inpaint_profile(sess) or "DESTEKLENMİYOR"
    return f"girişler: {ins} | çıkışlar: {outs} | düzen: {prof}"


def inpaint_status(kind="manga_lama"):
    if kind == "opencv":
        return "hazır (yerleşik)"
    if not inpaint_ready(kind):
        return "indirilmemiş" if kind in INPAINT_MODELS else "dosya bulunamadı"
    if kind not in _inp_sessions:          # yüklemeden durum ver (yükleme arayüzü dondurur)
        return "indirildi (ilk kullanımda yüklenir; doğrulamak için 'Test et')"
    if not _inp_sessions[kind]:
        return f"kullanılamıyor ({_inp_errs.get(kind, '')})"
    if kind in _inp_failed:
        return "hazır ama son çalışmada HATA verdi: " + _inp_failed[kind]
    return "hazır"


_STRIP_TILE = 460


def _inpaint_plan(shape, origin, mask):
    """Bir silme işinin modele verilecek penceresi: ("win", (x0, y0, x1, y1)) ya da uzun ince şeritler için
    ("tiles", [(origin, mask), ...]). Maske boşsa None."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    H, W = shape[:2]
    ox, oy = origin
    mx0, mx1 = ox + xs.min(), ox + xs.max() + 1
    my0, my1 = oy + ys.min(), oy + ys.max() + 1
    span_w, span_h = mx1 - mx0, my1 - my0
    # Çok uzun ince şeritleri (ör. 900x50 px bölüm başlığı) tek 1600x1600 karede 512'ye küçültmek hem dokuyu
    # bulanıklaştırır hem de uzaktaki renkli logoları şeride bulaştırır; şerit ~460 px dilimlere bölünür.
    if max(span_w, span_h) > 520 and max(span_w, span_h) > 2.2 * max(1, min(span_w, span_h)):
        tiles = []
        if span_w >= span_h:
            for sx in range(xs.min(), xs.max() + 1, _STRIP_TILE):
                sub_m = mask[:, sx:min(mask.shape[1], sx + _STRIP_TILE)]
                if sub_m.any():
                    tiles.append(((ox + sx, oy), sub_m))
        else:
            for sy in range(ys.min(), ys.max() + 1, _STRIP_TILE):
                sub_m = mask[sy:min(mask.shape[0], sy + _STRIP_TILE), :]
                if sub_m.any():
                    tiles.append(((ox, oy + sy), sub_m))
        return ("tiles", tiles)
    side = max(192, int(max(span_w, span_h) * 1.8) + 32)
    cx, cy = (mx0 + mx1) // 2, (my0 + my1) // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(W, x0 + side), min(H, y0 + side)
    x0, y0 = max(0, x1 - side), max(0, y1 - side)
    return ("win", (int(x0), int(y0), int(x1), int(y1)))


def _plan_rect(shape, plan):
    """İşin okuyup yazabileceği tüm alan (dilimli işlerde dilim pencerelerinin birleşimi)."""
    if plan is None:
        return None
    if plan[0] == "win":
        return plan[1]
    rs = [r for r in (_plan_rect(shape, _inpaint_plan(shape, o, m)) for o, m in plan[1]) if r]
    if not rs:
        return None
    return (min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs))


def _rects_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def run_inpaint(img, origin, mask, kind="manga_lama", _raise=False):
    # İmza değişmemeli: Kaggle/Colab (colab_heavy.py) bu fonksiyonu sarmalıyor.
    return _run_inpaint(img, origin, mask, kind, _raise, None, None)


def _run_inpaint(img, origin, mask, kind, _raise, sess, sess_lock):
    import cv2
    sess = sess or get_inpaint_session(kind)
    if sess is None:
        return False
    is_dml = "DmlExecutionProvider" in sess.get_providers()
    if is_dml and kind in _dml_run_failed:
        # GPU bu modelde daha önce hata verdi: her işte yeniden denenip zaman kaybedilmez
        cpu_s = get_cpu_inpaint_session(kind)
        if cpu_s is not None:
            sess, sess_lock, is_dml = cpu_s, _cpu_inp_lock, False
    lk = sess_lock or (_dml_lock if is_dml else _lock)
    try:
        prof = _inpaint_profile(sess)
        if prof is None:
            raise RuntimeError("desteklenmeyen model girişleri: " + inspect_inpaint(kind))
        plan = _inpaint_plan(img.shape, origin, mask)
        if plan is None:
            return True
        if plan[0] == "tiles":
            return all(run_inpaint_batch(img, plan[1], kind=kind, _raise=_raise))
        H, W = img.shape[:2]
        ox, oy = origin
        x0, y0, x1, y1 = plan[1]
        crop = img[y0:y1, x0:x1].copy()
        cm = np.zeros(crop.shape[:2], np.uint8)
        full = np.zeros((H, W), np.uint8)
        mh = min(mask.shape[0], H - oy)
        mw = min(mask.shape[1], W - ox)
        if mh > 0 and mw > 0:
            full[oy:oy + mh, ox:ox + mw] = mask[:mh, :mw] > 0
        cm[:] = full[y0:y1, x0:x1]

        inps = sess.get_inputs()
        im_inp = next((i for i in inps if len(i.shape) == 4 and i.shape[1] in (3, 4)), inps[0])
        shp = im_inp.shape
        th, tw = _dim(shp[2]), _dim(shp[3])
        im_res = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m_res = (cv2.resize(cm, (tw, th), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        feeds = {}
        if prof == "rgbm":
            feeds[inps[0].name] = np.concatenate([im_res.transpose(2, 0, 1), m_res[None]], axis=0)[None]
        else:
            for inp in inps:
                is_mask = "mask" in inp.name.lower() or (len(inp.shape) == 4 and inp.shape[1] == 1)
                feeds[inp.name] = m_res[None, None] if is_mask else im_res.transpose(2, 0, 1)[None]
        for inp in inps:
            if "float16" in inp.type:
                feeds[inp.name] = feeds[inp.name].astype(np.float16)
        try:
            with lk:
                out = np.asarray(sess.run(None, feeds)[0], dtype=np.float32)
        except Exception as e:
            if not is_dml:
                raise
            # GPU çalışırken hata verdi (ör. 1 GB VRAM yetmedi): bu iş ve bu oturumdaki sonraki işler CPU'da
            _dml_run_failed[kind] = f"{e.__class__.__name__}: {str(e)[:200]}"
            cpu_s = get_cpu_inpaint_session(kind)
            if cpu_s is None:
                raise
            with _cpu_inp_lock:
                out = np.asarray(cpu_s.run(None, feeds)[0], dtype=np.float32)
        if out.ndim == 4:
            out = out[0]
        if out.ndim != 3:
            raise RuntimeError(f"beklenmeyen çıkış şekli: {out.shape}")
        if out.shape[0] in (1, 3):
            out = out.transpose(1, 2, 0)
        if out.min() < -0.1:
            out = (out + 1.0) * 127.5
        elif out.max() <= 1.5:
            out = out * 255.0
        if not np.isfinite(out).all():
            raise RuntimeError("model geçersiz (NaN/sonsuz) değer üretti")
        out = np.clip(out, 0, 255).astype(np.uint8)
        out = cv2.resize(out, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        sel = cm > 0
        img[y0:y1, x0:x1][sel] = out[sel]
        _inp_failed.pop(kind, None)
        return True
    except Exception as e:
        _inp_failed[kind] = f"{e.__class__.__name__}: {e}"
        if _raise:
            raise
        return False


def inpaint_device(kind):
    """Yazı silme modelinin nerede çalıştığı (günlük için)."""
    s = _inp_sessions.get(kind)
    if not s:
        return "CPU"
    if "DmlExecutionProvider" not in s.get_providers():
        return "CPU"
    if kind in _dml_run_failed:
        return "CPU (GPU hata verdi: " + _dml_run_failed[kind] + ")"
    return "GPU + CPU"


def run_inpaint_batch(img, tasks, kind="manga_lama", _raise=False):
    """tasks: [(origin, mask), ...]. DirectML GPU varsa işler GPU ve CPU arasında aynı anda paylaştırılır.
    Pencereleri çakışan işler yine sırayla çalışır (biri diğerinin silinmiş halini görür); böylece sonuç
    her çalıştırmada aynıdır ve tek tek sırayla çalıştırmakla bire bir aynı çıkar. GPU yoksa sırayla çalışır."""
    if not tasks:
        return []
    sess = get_inpaint_session(kind)
    if sess is None:
        return [False] * len(tasks)
    cpu_sess = None
    if len(tasks) >= 2 and "DmlExecutionProvider" in sess.get_providers() and kind not in _dml_run_failed:
        cpu_sess = get_cpu_inpaint_session(kind)
    if cpu_sess is None:
        return [run_inpaint(img, org, m, kind=kind, _raise=_raise) for org, m in tasks]

    n = len(tasks)
    rects = [_plan_rect(img.shape, _inpaint_plan(img.shape, o, m)) for o, m in tasks]
    deps = [[j for j in range(i) if rects[i] and rects[j] and _rects_overlap(rects[i], rects[j])] for i in range(n)]
    results = [False] * n
    pending = list(range(n))
    done = set()
    errors = []
    cond = threading.Condition()

    def worker(w_sess, w_lock, is_gpu):
        while True:
            with cond:
                while True:
                    if errors or not pending:
                        return
                    if is_gpu and kind in _dml_run_failed:
                        return              # GPU bozuldu: kalan işleri CPU iş parçacığı bitirir
                    idx = next((i for i in pending if all(j in done for j in deps[i])), None)
                    if idx is not None:
                        pending.remove(idx)
                        break
                    cond.wait()             # sıradaki işler, öbür iş parçacığının çalıştırdığı işi bekliyor
            try:
                org, m = tasks[idx]
                results[idx] = _run_inpaint(img, org, m, kind, _raise, w_sess, w_lock)
            except BaseException as e:
                with cond:
                    errors.append(e)
            finally:
                with cond:
                    done.add(idx)
                    cond.notify_all()

    tg = threading.Thread(target=worker, args=(sess, _dml_lock, True), daemon=True, name="silme-gpu")
    tc = threading.Thread(target=worker, args=(cpu_sess, _cpu_inp_lock, False), daemon=True, name="silme-cpu")
    tg.start(); tc.start()
    tg.join(); tc.join()
    if errors:
        raise errors[0]
    if pending:                             # hata yüzünden kalan işler (olmamalı) sırayla bitirilir
        for i in pending:
            results[i] = run_inpaint(img, tasks[i][0], tasks[i][1], kind=kind, _raise=_raise)
    return results


def selftest_inpaint(kind):
    import time
    if kind == "opencv":
        return True, "OpenCV yerleşik, test gerekmez."
    if not inpaint_ready(kind):
        return False, "model dosyası yok"
    t = time.time()
    try:
        yy, xx = np.mgrid[0:640, 0:640]
        img = np.stack([(xx * 255 // 639), (yy * 255 // 639), np.full_like(xx, 128)], axis=-1).astype(np.uint8)
        orig = img.copy()
        mask = np.zeros((60, 120), np.uint8)
        mask[:] = 1
        ok = run_inpaint(img, (260, 290), mask, kind, _raise=True)
        if not ok:
            return False, "model yüklenemedi: " + _inp_errs.get(kind, "")
        outside = np.ones((640, 640), bool)
        outside[290:350, 260:380] = False
        if (img[outside] != orig[outside]).any():
            return False, "model maske dışındaki pikselleri değiştirdi"
        diff = float(np.abs(img[290:350, 260:380].astype(int) - orig[290:350, 260:380].astype(int)).mean())
        return True, f"test geçti ({time.time() - t:.1f} sn; ort. değişim {diff:.0f})"
    except Exception as e:
        return False, f"{e.__class__.__name__}: {e}"
