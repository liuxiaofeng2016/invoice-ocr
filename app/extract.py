# -*- coding: utf-8 -*-
"""Invoice OCR adapter: PaddleOCR + rule extraction -> Glority-compatible JSON.

The OA servers expose AVX2, so the CPU build of PaddleOCR runs there natively.
Models ship with the service and are loaded from an ASCII-only directory:
Paddle's Windows inference layer cannot open paths with non-ASCII characters.
"""
import base64
import io
import os
import re
import shutil
import subprocess
import unicodedata
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional

import logging

log = logging.getLogger("invoice-ocr")


@dataclass
class Line:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def yc(self):
        return (self.y1 + self.y2) / 2

    @property
    def xc(self):
        return (self.x1 + self.x2) / 2


def _tool_path(name: str) -> str:
    """优先使用随服务打包的 poppler 工具，其次回退 PATH。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local = os.path.join(root, "tools", "poppler", name + ".exe")
    return local if os.path.exists(local) else name


def _cap_image_size(path: str, tmpdir: str) -> str:
    """统一像素上限（OOM 防护：手机照片可达 9000px，解码+副本会撑爆内存），
    并把 cv2 读不了的格式（如 iPhone HEIC）经 PIL 转码。"""
    max_side = int(os.getenv("OCR_MAX_SIDE", "3000"))
    img = None
    try:
        import cv2
        img = cv2.imread(path)
    except Exception:
        img = None
    if img is None:
        try:
            from PIL import Image
            try:
                import pillow_heif  # HEIC 支持，未安装则跳过
                pillow_heif.register_heif_opener()
            except ImportError:
                pass
            with Image.open(path) as pil:
                pil = pil.convert("RGB")
                pil.thumbnail((max_side, max_side))
                conv = os.path.join(tmpdir, "conv.jpg")
                pil.save(conv, quality=92)
                return conv
        except Exception:
            raise ValueError("无法解析图片%s，请上传 JPG/PNG/PDF" % os.path.splitext(path)[1])
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return path
    r = max_side / m
    img = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
    small = os.path.join(tmpdir, "small.jpg")
    cv2.imwrite(small, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return small


def _order_quad(pts):
    """左上/右上/右下/左下排序（透视变换用）。"""
    import numpy as np
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype="float32")


def _enhance_for_ocr(path: str, tmpdir: str) -> str:
    """失败兜底用：CLAHE 局部对比度增强 + 轻度锐化（2026-11-25）。

    只作为“号码+金额全空”时的重试手段，绝不改变正常识别路径。
    """
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            return path
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g = clahe.apply(gray)
        blur = cv2.GaussianBlur(g, (0, 0), 3)
        sharp = cv2.addWeighted(g, 1.5, blur, -0.5, 0)
        out = os.path.join(tmpdir, "enh.png")
        cv2.imwrite(out, cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR))
        return out if os.path.exists(out) and os.path.getsize(out) > 5000 else path
    except Exception:
        return path


def _perspective_correct(path: str, tmpdir: str) -> str:
    """拍照件透视/倾斜矫正：检测最大四边形票面并做四点变换（2026-11-25）。

    保守策略：四边形面积占画面 30%~99% 才应用（整页扫描件占满画面时不处理）；
    任何异常或检测失败都返回原路径，绝不因预处理丢内容。
    """
    try:
        import cv2
        import numpy as np
        img = cv2.imread(path)
        if img is None:
            return path
        h, w = img.shape[:2]
        if min(h, w) < 400:
            return path
        scale = 800.0 / max(h, w) if max(h, w) > 1000 else 1.0
        small = cv2.resize(img, None, fx=scale, fy=scale) if scale != 1.0 else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not cnts:
            return path
        quad = None
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            ratio = cv2.contourArea(approx) / float(small.shape[0] * small.shape[1])
            if 0.30 <= ratio <= 0.985:
                quad = approx.reshape(4, 2) / scale
                break
        if quad is None:
            return path
        tl, tr, br, bl = _order_quad(quad)
        width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
        height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
        if width < 300 or height < 200:
            return path
        dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                       dtype="float32")
        m = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype="float32"), dst)
        warped = cv2.warpPerspective(img, m, (int(width), int(height)))
        out = os.path.join(tmpdir, "deskew.png")
        cv2.imwrite(out, warped)
        return out if os.path.exists(out) and os.path.getsize(out) > 5000 else path
    except Exception:
        return path


def _fix_radicals(s: str) -> str:
    """康熙部首区(U+2E80–U+2FDF)按 NFKC 折算成常规汉字（2026-11-26 field0119 语料 30+ 例）。

    部分票样 PDF 的 ToUnicode 把 月/日/山/食 等映射成部首字符（⽉⽇⼭⻝），
    导致 开票日期/年月日 及购销方名称匹配失败；只折算部首区，不影响全角等其他形态。
    """
    if not any(0x2E80 <= ord(ch) <= 0x2FDF for ch in s):
        return s
    return "".join(
        unicodedata.normalize("NFKC", ch) if 0x2E80 <= ord(ch) <= 0x2FDF else ch
        for ch in s
    )


def _is_pdf(data: bytes) -> bool:
    """PDF 头守卫：部分生成器在 %PDF 前有空白/二进制填充（规范允许头部前 ≤1024 字节垃圾），
    严格 startswith 会把这些 PDF 全部错送图片路径并 500（2026-11-26 field0119 语料实测 6 例）。"""
    return data[:1024].find(b"%PDF-") != -1


def _prepare_image(data: bytes) -> str:
    """Write bytes to a temp file; render a PDF's first page. Caller removes the dir."""
    tmpdir = tempfile.mkdtemp(prefix="ocr-")
    if _is_pdf(data):
        pdf_path = os.path.join(tmpdir, "in.pdf")
        with open(pdf_path, "wb") as fh:
            fh.write(data)
        prefix = os.path.join(tmpdir, "page")
        try:
            subprocess.run([_tool_path("pdftoppm"), "-r", "220", "-png", "-f", "1", "-l", "1",
                            pdf_path, prefix],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            candidates = [os.path.join(tmpdir, n) for n in os.listdir(tmpdir)
                          if n.startswith("page") and n.endswith(".png")]
            if not candidates:
                raise ValueError("PDF 转图失败")
            return tmpdir + "|" + _cap_image_size(candidates[0], tmpdir)
        except Exception:
            # 兜底：没有 poppler 时用 PyMuPDF 渲染。
            try:
                import pymupdf
                doc = pymupdf.open(filename=pdf_path)
                if doc.page_count == 0:
                    raise ValueError("PDF 没有页面")
                path = os.path.join(tmpdir, "page1.png")
                doc[0].get_pixmap(dpi=220).save(path)
                doc.close()
                return tmpdir + "|" + _cap_image_size(path, tmpdir)
            except ValueError:
                raise
            except Exception as e:
                raise ValueError("PDF 转图失败: %s" % e)
    if data[:4] == b"PK\x03\x04":
        # OFD 本质是 zip：取其中体积最大的图片作为票面
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                imgs = [n for n in zf.namelist()
                        if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))]
                if not imgs:
                    raise ValueError("OFD 中未找到图片")
                name = max(imgs, key=lambda n: zf.getinfo(n).file_size)
                ext = os.path.splitext(name)[1].lower() or ".png"
                path = os.path.join(tmpdir, "ofd" + ext)
                with open(path, "wb") as fh:
                    fh.write(zf.read(name))
                return tmpdir + "|" + _cap_image_size(path, tmpdir)
        except zipfile.BadZipFile:
            raise ValueError("无法解析 OFD/zip 文件")
    ext = ".png"
    if data[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif data[:4] in (b"II*\x00", b"MM\x00*"):
        ext = ".tif"
    path = os.path.join(tmpdir, "in" + ext)
    with open(path, "wb") as fh:
        fh.write(data)
    return tmpdir + "|" + _cap_image_size(path, tmpdir)


_PADDLE_ENGINE = None


def _model_root() -> str:
    override = os.getenv("OCR_MODEL_DIR")
    if override:
        return override
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _get_paddle_engine():
    global _PADDLE_ENGINE
    if _PADDLE_ENGINE is None:
        from paddleocr import PaddleOCR
        root = _model_root()
        # 允许通过环境变量切换更大档位模型（如 PP-OCRv4 server），不设则用随包 mobile 模型
        det_dir = os.getenv("OCR_DET_MODEL_DIR") or os.path.join(root, "ch_PP-OCRv4_det_infer")
        rec_dir = os.getenv("OCR_REC_MODEL_DIR") or os.path.join(root, "ch_PP-OCRv4_rec_infer")
        _PADDLE_ENGINE = PaddleOCR(
            use_angle_cls=os.getenv("OCR_USE_CLS", "0") == "1",
            lang="ch",
            show_log=False,
            det_model_dir=det_dir,
            rec_model_dir=rec_dir,
            cls_model_dir=os.path.join(root, "ch_ppocr_mobile_v2.0_cls_infer"),
            rec_char_dict_path=os.path.join(root, "ppocr_keys_v1.txt"),
            det_limit_side_len=int(os.getenv("OCR_DET_SIDE", "960")),
            rec_batch_num=int(os.getenv("OCR_REC_BATCH", "6")),
            cpu_threads=int(os.getenv("OCR_THREADS", "10")),
            enable_mkldnn=os.getenv("OCR_MKLDNN", "0") == "1",
            # 检测后处理参数（票据小字号/密集行可调，2026-11-25）
            **({"det_db_thresh": float(os.environ["OCR_DET_THRESH"])} if os.getenv("OCR_DET_THRESH") else {}),
            **({"det_db_box_thresh": float(os.environ["OCR_BOX_THRESH"])} if os.getenv("OCR_BOX_THRESH") else {}),
            **({"det_db_unclip_ratio": float(os.environ["OCR_UNCLIP_RATIO"])} if os.getenv("OCR_UNCLIP_RATIO") else {}),
        )
    return _PADDLE_ENGINE


def ocr_lines(image_path: str, psm: str = "3") -> List[Line]:
    """Run PaddleOCR and convert its quadrilaterals to Line objects."""
    engine = _get_paddle_engine()
    result = engine.ocr(image_path, cls=False)
    if not result or not result[0]:
        return []
    lines = []
    for item in result[0]:
        box, payload = item[0], item[1]
        text = payload[0] if isinstance(payload, (list, tuple)) else payload
        if not text:
            continue
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        lines.append(Line(str(text), min(xs), min(ys), max(xs), max(ys)))
    lines.sort(key=lambda l: (round(l.yc / 12), l.x1))
    return lines


def _norm(s: str) -> str:
    # NFKC 归一：OCR 常把“子”识成康熙部首“⼦”等异体/兼容字符（2026-11-24）
    try:
        import unicodedata
        s = unicodedata.normalize("NFKC", s)
    except Exception:
        pass
    return (s.replace("：", ":").replace("，", ",").replace("（", "(").replace("）", ")")
             .replace("￥", "¥").replace(" ", ""))


_USCC_CHARS = "0123456789ABCDEFGHJKLMNPQRTUWXY"
# 常见计量单位（用于识别“单位值落到规格型号列”的错位，2026-11-25）
_UNIT_TOKENS = {"个", "件", "台", "套", "米", "箱", "次", "张", "本", "支", "瓶", "包", "桶",
                "升", "吨", "公斤", "千克", "克", "份", "条", "盒", "辆", "座", "间", "晚", "项", "笔", "票", "页", "批", "组", "台班",
                "人", "天", "月", "年", "小时", "元", "公里", "千米"}
_USCC_WEIGHTS = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]

# 明细行数值 token：两侧不能紧贴字母/中文（排除车牌"沪A12345"、品名"92号"里的数字）
_VALUE_TOK_PAT = re.compile(
    r"(?<![0-9A-Za-z.\u4e00-\u9fa5])(\d{1,3}(?:\.\d+)?%|-?\d[\d,]*\.?\d*)(?![0-9A-Za-z])")
# 日期块（通行日期起/止等）：2026-09-24 / 20260924，不是数量/单价
_DATE_RANGE_PAT = re.compile(r"20\d{2}[-/年.]\s*\d{1,2}[-/月.]\s*\d{1,2}")


def _uscc_ok(code: str) -> bool:
    if len(code) != 18 or any(c not in _USCC_CHARS for c in code):
        return False
    total = sum(_USCC_CHARS.index(c) * w for c, w in zip(code[:17], _USCC_WEIGHTS))
    check = 31 - total % 31
    if check == 31:
        check = 0
    return _USCC_CHARS[check] == code[17]


def clean_uscc(raw: str) -> str:
    """Fix common OCR confusions and pick an 18-char candidate passing USCC checksum."""
    s = re.sub(r"[^0-9A-Za-z]", "", raw).upper()
    s = s.replace("O", "0").replace("I", "1").replace("S", "5").replace("Z", "2").replace("V", "Y")
    if len(s) == 18 and _uscc_ok(s):
        return s
    from itertools import combinations
    candidates = []
    for k in (1, 2, 3):
        if len(s) - k != 18:
            continue
        for idx in combinations(range(len(s)), k):
            cand = "".join(ch for i, ch in enumerate(s) if i not in idx)
            if _uscc_ok(cand):
                # 优先保留更多数字（减少 OCR 插入字母造成的误删）
                candidates.append((sum(ch.isdigit() for ch in cand), cand))
    if candidates:
        return max(candidates)[1]
    return s[:18] if len(s) >= 18 else s


def _find_val(text: str, label_patterns: List[str]) -> Optional[str]:
    for pat in label_patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).strip(" :：,，;；")
    return None


def detect_type(text: str) -> str:
    """返回插件 LEXMISCIV_BILLKIND 约定的 OCR type，不是 Glority 文档语义。"""
    t = _norm(text)

    # 机动车/二手车：都含“销售统一发票”，必须先于普通增值税判断
    # 机动车/二手车：都含“销售统一发票”，必须先于普通增值税判断。
    # 2026-11-26 收紧：裸「二手车」宽分支会被销售方名称（二手车交易市场有限公司）污染，
    # 把标准数电普票错判成 10105（field0119 语料 5 例）——要求标题短语；宽分支仅对
    # 无“电子发票”字样且带车架号/登记证书等老式票结构特征的文本生效。
    if "二手车销售统一发票" in t or (
            "二手车" in t and "发票" in t and "电子发票" not in t
            and re.search(r"车架号|车辆识别代号|登记证书|转移登记|过户", t)):
        return "10105"
    if "机动车销售统一发票" in t or ("机动车" in t and "销售统一发票" in t):
        return "10104"

    # 航空行程单含“行程单”，必须早于火车/通用行程单
    if "航空运输电子客票行程单" in t or "电子客票行程单" in t or "航空运输电子客票" in t:
        return "10506"

    # 铁路/火车（插件里 10503=火车票）
    if "铁路电子客票" in t or "火车票" in t or ("铁路" in t and "票" in t):
        return "10503"
    # 铁路数电票兜底：内嵌字体缺失渲染成□（□□ 连续方块）+ 12306 + 车次特征
    if "□□" in t and "12306" in t and re.search(r"(?<![A-Za-z0-9])[GDCZTK]\d{2,4}(?![0-9A-Za-z])", t):
        return "10503"

    # 网约车/出行行程单：标题“行程单”+行程要素（行程人/行程时间/服务商/上车时间）优先于“出租车”字样，
    # 避免高德/滴滴/T3 等把“车型=出租车”的行程单误判成出租车发票（2026-11-24）。
    if "行程单" in t and re.search(r"行程人|行程时间|服务商|上车时间", t):
        return "20105"

    # 打车业务的增值税电子发票（旅客运输服务/客运服务费）→ 按发票处理（2026-11-24）
    # 注意：货物运输“*交通运输服务*运费”的专票不算，勿用“*交通运输服务*”通配
    if ("旅客运输服务" in t or "客运服" in t) and (
            "发票号码" in t or "开票日期" in t or "电子发票" in t):
        return "10108"

    # 出租车（插件里 10500=出租车票）；部分票面标题是英文 TAXI。
    # 标题被 OCR 打碎时按机打出租车强特征兜底：车号+里程+等候/上下车（2026-11-24）
    if "出租车" in t or "出租汽车" in t or "taxi" in t.lower():
        return "10500"
    if ("车号" in t and "里程" in t and ("等候" in t or "候时" in t or "上车" in t)) or (
            ("等候" in t or "候时" in t) and "上车" in t and "下车" in t):
        return "10500"
    # 标题被打碎到无法辨认（广州票 OCR 成 UANGZHOUTXI/"广州票务局"，且「车号」整行漏读、
    # 「候时」非「等候」）时，用**结构特征**兜底：上车+下车+里程/单价，且无任何增值税要素
    if ("上车" in t and "下车" in t and ("里程" in t or "单价" in t)
            and not any(k in t for k in ("税率", "税额", "价税合计", "纳税人识别号",
                                         "统一社会信用代码", "价税"))):
        return "10500"

    # 定额发票（插件里 10200=定额发票）。「客运定额发票」（湖南通用客运定额）也归定额，
    # 必须先于「客运+发票代码」的车船票规则，否则被抢成 10505（2026-11-25 用户两票拼图）
    if "定额发票" in t:
        return "10200"

    # 汽车客运/车船（插件里 10505=车船票）
    if "汽车客运补充发票" in t or "客运补充发票" in t or "汽车票" in t or "公路客运" in t:
        return "10505"
    if "旅客报销" in t or ("客运" in t and "发票代码" in t):
        return "10505"

    # 江苏高速通行费 → 通用机打发票（用户 2026-11-24 确认口径，billkind=8）；
    # 仅认票面标题“江苏省车辆通行费”，避免误伤销方为江苏公司的其他发票
    # 江苏通行费口径 = 10400（用户 2026-11-24 确认）。OCR 常把标题断行
    # （「江苏省车辆通」+「行费通用」），必须用去空白文本匹配（2026-11-25）
    if "江苏省车辆通行费" in re.sub(r"\s+", "", t):
        return "10400"

    # 过路费/通行费；带增值税特征的通行费仍按增值税票处理
    if "过路过桥" in t or "过路费" in t:
        return "10507"
    if "通行费" in t:
        if "价税合计" in t or "税率" in t or "税额" in t:
            flat_v = re.sub(r"\s+", "", t)
            # ① 数电票（20 位号码、无发票代码）优先——通行费数电票备注常写「不可用于增值税进项抵扣」，
            #    含「增值税」字样，绝不能用「增值税+普通发票」共现来判断（2026-11-26 6张470合集误判）
            _m_no = re.search(r"发票号码[:：]?\s*(\d{8,20})", flat_v)
            if _m_no and len(_m_no.group(1)) >= 20:
                return "10108"
            # ② 只有标题里的连续短语才算老版增值税票
            if "增值税电子专用发票" in flat_v or "增值税专用发票" in flat_v:
                return "10107" if "电子" in flat_v else "10100"
            if "增值税电子普通发票" in flat_v:
                return "10103" if "卷票" in flat_v else "10102"
            if "增值税普通发票" in flat_v:
                return "10103" if "卷票" in flat_v else "10101"
            # ③ 标题被章/旋转遮住时用票面要素：有 10-12 位发票代码 = 老版票，有校验码 = 电子票
            if re.search(r"发票代码[:：]?\s*\d{10,12}", flat_v):
                return "10102" if "校验码" in flat_v else "10101"
            return "10108"
        return "10507"

    # 增值税票：10104/10105 已被插件用于机动车/二手车，不能再用
    if "增值税电子专用发票" in t or ("电子发票" in t and "专用发票" in t):
        return "10107"
    if "增值税专用发票" in t:
        return "10100"
    if "增值税电子普通发票" in t:
        return "10102"
    # 数电票（电子发票（普通发票），无“增值税”前缀）→ 全电票模板；OCR 可能把标题拆行
    if ("电子发票" in t or "电子发" in t) and "普通发票" in t:
        return "10108"
    if "卷票" in t and "增值税" in t:
        return "10103"
    if "增值税普通发票" in t:
        return "10101"

    # 通用机打（插件里 10400=通用机打发票）
    if "通用机打发票" in t or "机打发票" in t:
        return "10400"

    # 非航空的出行行程单（插件里 20105=出行行程单）
    if "行程单" in t or "滴滴" in t or "网约车" in t:
        return "20105"

    # 纯发票代码、无价税合计/税率的票据，按汽车客运兜底
    if "发票代码" in t and "价税合计" not in t and "税率" not in t:
        return "10505"

    # 增值税/电子发票兜底：数电票是当前主流，残缺标题优先按全电票模板
    if "专用发票" in t:
        return "10107"
    if "电子发票" in t or "普通发票" in t or (
            re.search(r"(?<!\d)\d{20}(?!\d)", t) and "发票代码" not in t):
        return "10108"
    if "发票" in t:
        return "10400"
    return "10400"
    return "10506"


def _row_arith_ok(row: dict) -> bool:
    """数量×单价 与 金额 的一致性校验；缺列或非数字视为通过。"""
    try:
        q = float(row.get("quantity") or "")
        p = float(row.get("price") or "")
        t = float(row.get("total") or "")
    except (ValueError, TypeError):
        return True
    return abs(q * p - t) <= 0.05 + 0.02 * abs(t)


def _rezoom_row(image_path: str, tmpdir: str, box) -> Optional[dict]:
    """明细行算术校验不过时，把该行从原图裁剪放大 3 倍重新识别。"""
    try:
        import cv2
        img = cv2.imread(image_path)
        if img is None:
            return None
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        if x2 - x1 < 10 or y2 - y1 < 5:
            return None
        crop = img[y1:y2, x1:x2]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cpath = os.path.join(tmpdir, "rezoom_row.png")
        cv2.imwrite(cpath, crop)
        cl = ocr_lines(cpath)
        toks = []
        for l in cl:
            s = l.text.replace("\u3000", " ").replace(",", "")
            if _DATE_RANGE_PAT.search(s) or re.search(r"20\d{6}", s):
                continue
            for m in _VALUE_TOK_PAT.finditer(s):
                x = l.x1 + (l.x2 - l.x1) * (m.start() + m.end()) / 2 / max(len(s), 1)
                toks.append((m.group(1).replace(",", ""), x))
        if not toks:
            return None
        rate = next((t for t, _ in toks if t.endswith("%")), "")
        rx = next((x for t, x in toks if t == rate), 10 ** 9)
        left = sorted([(x, t) for t, x in toks if not t.endswith("%") and x < rx])
        right = [t for t, x in toks if not t.endswith("%") and x >= rx]
        row = {"quantity": "", "price": "", "total": "", "tax_rate": rate, "tax": ""}
        for _, tk in reversed(left):
            if not row["total"]:
                row["total"] = tk
            elif not row["price"]:
                row["price"] = tk
            elif not row["quantity"]:
                row["quantity"] = tk
        if right:
            row["tax"] = right[0]
        return row
    except Exception:
        log.exception("rezoom row failed")
        return None


def _extract_vat(text: str, lines: List[Line], type_code: str,
                 image_path: str = "", tmpdir: str = "") -> dict:
    # OCR 常把金额印成「43. 00」（小数点后有空格），会让金额/单价整体解析失败（2026-11-25 实测）
    text = re.sub(r"(\d)\s*\.\s*(\d{1,2})(?!\d)", r"\1.\2", text)
    t = _norm(text)
    res = {"type": type_code}

    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"发票号码[:]?([0-9]{8,20})"])
    if not number:
        m = re.search(r"\b(\d{20})\b", t)
        number = m.group(1) if m else None

    date = None
    for l in lines:
        if "开票日期" in l.text or "日期" in l.text:
            m = re.search(r"(20\d{2})[年\-/](\d{1,2})[月\-/](\d{1,2})", _norm(l.text))
            if m:
                date = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
                break
    if not date:
        m = re.search(r"(20\d{2})[年\-/](\d{1,2})[月\-/](\d{1,2})", t)
        if m:
            date = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))

    check_code = _find_val(t, [r"校验码[:]?([0-9]{6,20})"])

    names = []
    for l in lines:
        # 「名」与「称：」被旋转/竖排拆成两行时也要收（2026-11-25 旋转通行费票）
        if "名称" in l.text or re.search(r"称\s*[:：]", l.text):
            parts = re.split(r"名?\s*称\s*[:：]\s*", l.text)
            for part in parts[1:]:
                part = re.split(r"(?:统一社会信用代码|纳税人识别号|地址|电话|开户)", part)[0]
                part = part.replace("〈", "（").replace("(", "（").replace(")", "）")
                part = re.sub(r"^[A-Za-z0-9\s|:：=]+", "", part)
                part = re.sub(r"[A-Za-z]{1,3}\s*$", "", part)
                part = re.sub(r"\s+", "", part).strip()
                if len(part) >= 2:
                    names.append(part)
    raw_ids = re.findall(r"(?:统一社会信用代码|纳税人识别号)\s*[:：]?\s*([0-9A-Za-z]{15,24})", t)
    tax_ids = [clean_uscc(x) for x in raw_ids]
    if len(tax_ids) < 2:
        raw_ids = re.findall(r"\b([0-9A-Z]{18,20})\b", t)
        tax_ids = [clean_uscc(x) for x in raw_ids]

    # 名称与税号按出现顺序配对（旋转版式下先出现的是销售方，不能固定「第一个=购买方」）
    pairs = []
    for i in range(max(len(names), len(tax_ids))):
        pairs.append((names[i] if i < len(names) else None,
                      tax_ids[i] if i < len(tax_ids) else None))
    # 自家单位关键词（env OCR_OUR_COMPANY，逗号分隔）：命中者判为购买方，其余为销售方
    ours = [k for k in os.getenv("OCR_OUR_COMPANY", "").split(",") if k]  # 生产部署请设置 OCR_OUR_COMPANY=贵司单位名(多个逗号分隔)
    buyer_idx = next((i for i, (n, _x) in enumerate(pairs)
                      if n and any(k in n for k in ours)), 0)
    seller_idx = next((i for i in range(len(pairs)) if i != buyer_idx), None)
    buyer_name, buyer_tax = (pairs[buyer_idx] if buyer_idx < len(pairs) else (None, None))
    seller_name, seller_tax = (pairs[seller_idx] if seller_idx is not None and seller_idx < len(pairs)
                               else (None, None))

    amounts = []
    for l in lines:
        for m in re.finditer(r"¥?\s*(-?\d+(?:\.\d{2})?)", l.text):
            try:
                amounts.append((l.yc, l.x1, float(m.group(1))))
            except ValueError:
                pass

    def _band_text(anchor: Line, span: float = 40) -> str:
        """锚点行 + 同一 y 带内的相邻行（OCR 常把「（小写）」与「¥43.00」拆成两行，2026-11-25）。"""
        parts = [anchor.text] + [o.text for o in lines if o is not anchor and abs(o.yc - anchor.yc) <= span]
        blob = " ".join(parts)
        # 千分位逗号必须先去掉，否则 5,000.00 只会匹配到 000.00 → 金额变 0.00（2026-11-25 财政票据）
        blob = re.sub(r"(?<=\d),(?=\d{3})", "", blob)
        return re.sub(r"(\d)\s*\.\s*(\d{1,2})(?!\d)", r"\1.\2", blob)

    total_amount = None
    for key in ("小写", "价税合计"):
        for l in lines:
            if key in l.text:
                blob = _band_text(l)
                # ¥ 前缀优先，其次裸数字；跳过 0.00（税额/单价占位）
                mm = re.search(r"[¥￥]\s*(\d+\.\d{2})", blob)
                if not mm:
                    mm = next((m for m in re.finditer(r"(?<![\d.])(\d+\.\d{2})(?![\d])", blob)
                               if float(m.group(1)) != 0), None)
                if mm:
                    total_amount = f"{float(mm.group(1)):.2f}"
                    break
        if total_amount:
            break
    if not total_amount:
        # 大写金额兜底（「肆拾叁元整」→43.00）
        for l in lines:
            if "价税合计" in l.text or "大写" in l.text:
                mm = re.search(r"[零壹贰叁肆伍陆柒捌玖拾佰仟万]{2,}[圆元][整角分零壹贰叁肆伍陆柒捌玖]*",
                               _band_text(l, 60))
                if mm:
                    total_amount = _cn_amount(mm.group(0)) or None
                    break

    notax = tax = None
    for l in lines:
        if l.text.strip() in ("合", "计", "合计") or "合计" in l.text:
            row = [a for a in amounts if abs(a[0] - l.yc) < 18]
            if len(row) >= 2:
                notax = f"{row[0][2]:.2f}"
                tax = f"{row[-1][2]:.2f}"
                break
    if notax is None or tax is None:
        for l in lines:
            vals = re.findall(r"\d+\.\d{2}", l.text)
            if len(vals) >= 2:
                notax = notax or f"{float(vals[-3] if len(vals) >= 3 else vals[0]):.2f}"
                tax = tax or f"{float(vals[-1]):.2f}"
                break
            if len(vals) == 1 and notax is None and "¥" not in l.text:
                notax = f"{float(vals[0]):.2f}"
    if total_amount is None and notax and tax:
        try:
            total_amount = f"{float(notax) + float(tax):.2f}"
        except ValueError:
            pass

    rate = None
    for l in lines:
        if "%" in l.text:
            m = re.search(r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\s*%", l.text)
            if m:
                rate = m.group(1) + "%"
                break
    if not rate and notax and tax:
        try:
            if float(notax) != 0:
                rate = "%.0f%%" % (float(tax) / float(notax) * 100)
        except ValueError:
            pass

    content = None
    cands = []
    for l in lines:
        s = l.text.strip()
        if "名称" in s or "统一社会信用代码" in s or "纳税人识别号" in s:
            continue
        if "*" in s and re.search(r"[\u4e00-\u9fa5]", s):
            cands.append(s)
    if cands:
        best = max(cands, key=lambda s: (any(k in s for k in ("服务", "人工", "材料", "费")), len(s)))
        m = re.search(r"([\u4e00-\u9fa5]{2,12}[*＊][\u4e00-\u9fa5]{2,12})", best)
        content = m.group(1) if m else best.split()[0]
        content = re.sub(r"(?:项次|项目|规格型号|单位|数量|单价|金额|税率|税额)+$", "", content)

    comment = None
    for l in lines:
        if l.text.startswith("备注") or "备注:" in l.text:
            comment = l.text
            break
    if not comment:
        # 旋转/竖排版式下「备注」标签与内容分处不同行；汇总开具/车牌号等短行即备注内容（2026-11-25）
        for l in lines:
            lt = _norm(l.text)
            if re.fullmatch(r"(汇总开具|汇总|开具|汇总开票)", lt):
                comment = l.text.strip()
                break

    items = []
    # 表头列检测：通行费等票种没有 数量/单价/单位 列，不能把日期/车辆类型填进去。
    # OCR 常把表头拆成单字块（如“单”+“价”），按 x 排序拼接后再判，缺字时用单字兜底。
    header_line = next((l for l in lines if "项目名称" in l.text), None)
    has_qty_col = has_price_col = has_unit_col = True
    if header_line:
        band = sorted((l for l in lines if abs(l.yc - header_line.yc) <= 14),
                      key=lambda l: l.x1)
        header_text = _norm("".join(l.text for l in band))
        has_qty_col = "数量" in header_text or "数" in header_text
        has_price_col = "单价" in header_text or "价" in header_text
        has_unit_col = "单位" in header_text or "位" in header_text
    name_lines = [l for l in lines
                  if "*" in l.text and re.search(r"[\u4e00-\u9fa5]", l.text)
                  and "项目名称" not in l.text]
    if name_lines:
        name_lines = sorted(name_lines, key=lambda l: l.yc)
        groups = []
        current = [name_lines[0]]
        for l in name_lines[1:]:
            if abs(l.yc - current[-1].yc) <= 14:
                current.append(l)
            else:
                groups.append(current)
                current = [l]
        groups.append(current)
        for group in groups:
            name_line = min(group, key=lambda l: l.x1)
            name = re.sub(r"\s+", "", name_line.text)
            row = {"name": name, "specification": "", "unit": "", "quantity": "",
                   "price": "", "total": "", "tax_rate": "", "tax": ""}
            row_tokens = []
            unit_candidates = []
            row_line_objs = [name_line]
            for l in lines:
                if l in group or abs(l.yc - name_line.yc) > 14:
                    continue
                if l.x1 < name_line.x1:
                    continue
                row_line_objs.append(l)
                # 保留空格：同一框内“数量 单价”两个数字不能被粘连
                stripped = l.text.replace("\u3000", " ").replace(",", "")
                # 单位（升/吨/个…）：表头有“单位”列时才收集纯中文短块
                if has_unit_col:
                    utext = l.text.strip()
                    if (re.fullmatch(r"[\u4e00-\u9fa5]{1,4}", utext)
                            and l.x1 >= name_line.x2 - 2
                            and not any(k in utext for k in
                                        ("项目名称", "规格型号", "单位", "数量", "单价",
                                         "金额", "税率", "税额", "征收率", "合计", "价税"))):
                        unit_candidates.append((l.x1, utext))
                # 日期块（通行日期起/止）不是数量/单价
                if _DATE_RANGE_PAT.search(stripped) or re.search(r"20\d{6}", stripped):
                    continue
                for m in _VALUE_TOK_PAT.finditer(stripped):
                    x = l.x1 + (l.x2 - l.x1) * (m.start() + m.end()) / 2 / max(len(stripped), 1)
                    row_tokens.append((m.group(1).replace(",", ""), x))
            if not row_tokens:
                continue
            rate_tok = next((t for t, _ in row_tokens if t.endswith("%")), "")
            rate_x = next((x for t, x in row_tokens if t == rate_tok), None)
            if rate_x is None:
                rate_x = 10 ** 9
            left = sorted([(x, t) for t, x in row_tokens if not t.endswith("%") and x < rate_x])
            right = [t for t, x in row_tokens if not t.endswith("%") and x >= rate_x]
            for _, tok in reversed(left):
                if not row["total"]:
                    row["total"] = f"{float(tok):.2f}"
                elif has_price_col and not row["price"]:
                    row["price"] = tok  # 单价可能含高精度小数（如成品油），保留原样
                elif has_qty_col and not row["quantity"]:
                    row["quantity"] = tok
            if rate_tok:
                row["tax_rate"] = rate_tok
            if right:
                row["tax"] = f"{float(right[0]):.2f}"
            if unit_candidates:
                num_x = min(x for _, x in row_tokens) if row_tokens else rate_x
                cands = [(x, t) for x, t in unit_candidates if x < num_x]
                if cands:
                    row["unit"] = max(cands)[1]
            # 算术一致性校验：数量×单价 与 金额 不符时，裁剪放大该行重新识别
            if (image_path and tmpdir and row["quantity"] and row["price"]
                    and row["total"] and not _row_arith_ok(row) and row_line_objs):
                bx1 = min(l.x1 for l in row_line_objs) - 8
                bx2 = max(l.x2 for l in row_line_objs) + 8
                nr = _rezoom_row(image_path, tmpdir,
                                 (bx1, name_line.y1 - 8, bx2, name_line.y2 + 8))
                if nr and nr.get("total") and _row_arith_ok(nr):
                    row["quantity"] = nr.get("quantity", "")
                    row["price"] = nr.get("price", "")
                    row["total"] = f"{float(nr['total']):.2f}"
                    if nr.get("tax_rate"):
                        row["tax_rate"] = nr["tax_rate"]
                    if nr.get("tax"):
                        try:
                            row["tax"] = f"{float(nr['tax']):.2f}"
                        except (ValueError, TypeError):
                            row["tax"] = ""
                    log.info("rezoom corrected row: qty=%s price=%s total=%s",
                             row["quantity"], row["price"], row["total"])
            if not row["total"] and (row["tax"] or row["price"]):
                continue
            if row["total"] or row["tax"]:
                items.append(row)
    if items:
        # 明细金额合计 与 票面合计 交叉校验（仅告警，用于发现识别错误）
        if notax:
            try:
                ssum = sum(float(it["total"]) for it in items if it.get("total"))
                pre = float(notax)
                if abs(ssum - pre) > 0.05 + 0.02 * abs(pre):
                    log.warning("item totals sum %.2f != pretax %s (possible misread)",
                                ssum, notax)
            except (ValueError, TypeError):
                pass
        res["InvoicesDetail"] = items

    # 税额/税率兜底：旋转/竖排版式下「税率 3%」「税额 1.52」常与明细分离（2026-11-25 旋转通行费票）
    if not tax:
        mm = re.search(r"税\s*额\s*[:：]?\s*[¥￥]?\s*(\d+\.\d{2})", t)
        if mm:
            tax = f"{float(mm.group(1)):.2f}"
    if not rate:
        mm = re.search(r"税率\s*/?\s*(?:征收率)?\s*[:：]?\s*(\d{1,3})\s*%", t)
        if mm:
            rate = mm.group(1) + "%"
    # 明细兜底：有购买内容/金额但明细为空时，用合计数据合成一行（插件明细必填）
    if not res.get("InvoicesDetail") and content and (notax or total_amount):
        row = {"name": content, "specification": "", "unit": "", "quantity": "1",
               "price": notax or total_amount, "total": notax or total_amount,
               "tax_rate": rate or "", "tax": tax or ""}
        res["InvoicesDetail"] = [row]

    issuer = None
    for l in lines:
        m = re.search(r"开票人\s*[:：]\s*([\u4e00-\u9fa5A-Za-z0-9]{1,10})", l.text)
        if m:
            issuer = m.group(1)
            break
    if issuer:
        res["Issuer"] = issuer

    if code:
        res["InvoiceCode"] = code
    if number:
        res["InvoiceNumber"] = number
    if date:
        res["InvoiceDate"] = date
    if check_code:
        res["InvoiceCheckCode"] = check_code
    if seller_tax:
        res["TaxpayerCode"] = seller_tax
    if seller_name:
        res["InvoiceCompany"] = seller_name
    if buyer_tax:
        res["BuyerTaxCode"] = buyer_tax
    if buyer_name:
        res["BuyerCompany"] = buyer_name
    if notax:
        res["TotalPrice"] = notax
    if tax:
        res["TotalTaxPrice"] = tax
    if total_amount:
        res["Amount"] = total_amount
    if rate:
        res["Taxrate"] = rate
    # 购销方「地址、电话」「开户行及账号」：旋转/竖排版式下标签与值分行，
    # 按出现顺序与名称顺序配对（本批票的地址/银行行序与名称行序一致，2026-11-25）
    addr_lines, bank_lines = [], []
    for l in lines:
        txt = l.text.strip()
        if not txt:
            continue
        if re.search(r"\d{3,4}\s*-\s*\d{7,8}", txt) and re.search(r"(路|街|道|号|镇|区|市)", txt)                 and not re.search(r"^\s*电话\s*[:：]?\s*$", txt):
            addr_lines.append(re.sub(r"^.*?(?:地址|电话)[^：:]*[:：]\s*", "", txt).strip())
        elif re.search(r"(银行|支行|信用社|分理处)", txt) and re.search(r"\d{12,}", txt):
            bank_lines.append(re.sub(r"^.*?账号[:：]?\s*", "", txt).strip())

    def _paired(values, want_buyer: bool):
        if not values:
            return None
        order = [i for i, (n, _x) in enumerate(pairs)
                 if (i == buyer_idx) == want_buyer]
        idx = order[0] if order else (0 if want_buyer else 1)
        return values[idx] if idx < len(values) else values[0]

    b_addr, s_addr = _paired(addr_lines, True), _paired(addr_lines, False)
    b_bank, s_bank = _paired(bank_lines, True), _paired(bank_lines, False)
    if b_addr:
        res["BuyerAddrTel"] = b_addr
    if s_addr:
        res["SellerAddrTel"] = s_addr
    if b_bank:
        res["BuyerBankAccount"] = b_bank
    if s_bank:
        res["SellerBankAccount"] = s_bank

    if content:
        res["BuyContent"] = content
    if comment:
        res["InvoiceComment"] = comment
    # 机器编号 / 收款人 / 复核（旋转版式下这些是独立短行，2026-11-25）
    mc = _find_val(t, [r"机器编号[:：]?\s*([0-9]{10,20})"])
    if mc:
        res["MachineCode"] = mc
    rcp = _find_val(t, [r"收款人[:：]?\s*([一-龥]{2,4})"])
    if rcp:
        res["Receiptor"] = rcp
    rvw = _find_val(t, [r"复核[:：]?\s*([一-龥]{2,4})"])
    if rvw:
        res["Reviewer"] = rvw
    res["InvoiceCategoryCode"] = {"10100": "01", "10101": "04", "10102": "10",
                                  "10104": "03", "10105": "15", "10107": "31",
                                  "10108": "32"}.get(type_code, "10")
    return res


def _extract_bus(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10505"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"(?:发票号码|发标号码|发养机|号码)[:]?([0-9]{8,12})"])
    if not number:
        nums = re.findall(r"\b([0-9]{8,12})\b", t)
        nums = [n for n in nums if n != code]
        if nums:
            pref = [n for n in nums if n.startswith("4")]
            number = pref[0] if pref else max(nums, key=len)
    vals = []
    for l in lines:
        for m in re.finditer(r"\b(\d{1,4}\.\d{2})\b", l.text):
            try:
                vals.append(float(m.group(1)))
            except ValueError:
                pass
    amount = f"{max(vals):.2f}" if vals else None
    if code:
        res["InvoiceCode"] = code
    if number:
        res["InvoiceNumber"] = number
    if amount:
        res["Amount"] = amount
        res["TotalPrice"] = amount
    res["Name"] = "汽车客运补充发票"
    res["InvoiceCategoryCode"] = "5"
    return res


def _extract_bus_items(text: str, lines: List[Line]) -> List[dict]:
    """一张图里可能并排多张汽车客运票，按发票号码拆成多条。"""
    base = _extract_bus(text, lines)
    numbers = []
    for match in re.finditer(r"(?:发票号码|发标号码|发养机|号码)[:：]?\s*([0-9]{8,12})", text):
        value = match.group(1)
        if value not in numbers:
            numbers.append(value)

    # 客运票的号码上下联各印一次；PaddleOCR 偶尔会把其中一联读花。
    # 票号固定 8 位，用全图 8 位数字去重兜底，避免依赖“发票号码”字样。
    extras = []
    for match in re.finditer(r"(?<!\d)(\d{8})(?!\d)", text):
        value = match.group(1)
        if value != base.get("InvoiceCode") and value not in extras:
            extras.append(value)
    if len(extras) >= 2:
        numbers = extras
    elif len(numbers) <= 1 and extras:
        numbers = extras

    if len(numbers) <= 1:
        return [base]

    codes = []
    for match in re.finditer(r"发票代码[:：]?\s*([0-9]{10,12})", text):
        value = match.group(1)
        if value not in codes:
            codes.append(value)

    amount = base.get("Amount")
    items = []
    for index, number in enumerate(numbers):
        item = {
            "type": "10505",
            "InvoiceNumber": number,
            "InvoiceCode": codes[index] if index < len(codes) else (codes[0] if codes else ""),
            "Name": "汽车客运补充发票",
            "InvoiceCategoryCode": "5",
        }
        if amount:
            item["Amount"] = amount
            item["TotalPrice"] = amount
        items.append(item)
    log.info("bus multi-invoice detected: %d", len(items))
    return items


def _pdf_text_pymupdf(image_bytes: bytes) -> str:
    """用 PyMuPDF 取文本层（对列排版/折行比 pdftotext -layout 更稳，2026-11-25）。"""
    if not _is_pdf(image_bytes):
        return ""
    try:
        import pymupdf
        doc = pymupdf.open(stream=image_bytes, filetype="pdf")
        text = "\n".join(page.get_text("text", sort=True) for page in doc)
        doc.close()
        return _fix_radicals(text) if text.strip() else ""
    except Exception as e:
        log.warning("PyMuPDF text extraction failed: %s", e)
        return ""


def _pdf_text_layer(image_bytes: bytes) -> str:
    """数字 PDF 直接取文本层，比 OCR 准确得多。"""
    if not _is_pdf(image_bytes):
        return ""
    try:
        proc = subprocess.run(
            [_tool_path("pdftotext"), "-layout", "-enc", "UTF-8", "-", "-"],
            input=image_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return _fix_radicals(proc.stdout.decode("utf-8", "replace"))
        log.warning("pdftotext failed: %s", proc.stderr.decode("utf-8", "replace")[:300])
    except Exception as e:
        log.warning("pdftotext unavailable: %s", e)
    try:
        import pymupdf
        doc = pymupdf.open(stream=image_bytes, filetype="pdf")
        text = "\n".join(page.get_text("text", sort=True) for page in doc)
        doc.close()
        return _fix_radicals(text) if text.strip() else ""
    except Exception as e:
        log.warning("PyMuPDF text extraction failed: %s", e)
    return ""


def _money(text: str) -> str:
    return text.replace("¥", "").replace(",", "").strip()


def _date_val(t: str, labels=("开票日期", "日期")) -> Optional[str]:
    for label in labels:
        m = re.search(label + r"[:：]?\s*(20\d{2})[年\-/\.](\d{1,2})[月\-/\.](\d{1,2})", t)
        if m:
            return "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    m = re.search(r"(20\d{2})[年\-/\.](\d{1,2})[月\-/\.](\d{1,2})", t)
    if m:
        return "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    return None


def _money_val(t: str, labels=("价税合计", "合计", "金额", "票价", "总金额")) -> Optional[str]:
    # 金额前可能带货币代码（航空行程单“合计CNY710.00”、境外票 USD/SGD 等）（2026-11-24）
    for label in labels:
        m = re.search(label + r"[:：]?\s*[¥￥]?\s*(?:CNY|RMB|USD|HKD|SGD|THB|IDR|MYR|VND|PHP)?\s*([0-9][0-9,]*\.?[0-9]{0,2})", t)
        if m:
            return _money(m.group(1))
    return None


def _text_val(t: str, labels, max_chars: int = 30) -> Optional[str]:
    stop = (r"(?:纳税人识别号|统一社会信用代码|地址|电话|开户|账号|金额|税额|价税合计|"
            r"到达站|出发站|上车站|下车站|旅客姓名|姓名|身份证号|证件号|车次|乘车日期|"
            r"开车时间|座位号|席位|厂牌型号|车辆型号|发动机号码|发动机号|车辆识别代号|"
            r"车架号|车牌号|车牌|登记证号|登记编号|开票人|票价|合计|入口|出口|服务名称|"
            r"开始日期|结束日期|手机号|检票口|销售方|购买方|销方|购方|附加费|登记)")
    for label in labels:
        m = re.search(label + r"[:：]?\s*([^\n\r]{1,%d})" % max_chars, t)
        if m:
            value = re.split(stop, m.group(1))[0].strip(" :：,，;；")
            if value:
                return value
    return None


def _put(res: dict, key: str, value) -> None:
    if value not in (None, ""):
        res[key] = value


def _extract_train(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10503"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"(?:发票号码|票号|编号)[:]?([0-9]{6,20})"])
    train = _find_val(t, [r"(?:车次)[:]?([GDCZTKSY]?\d{1,5})"])
    if not train:
        m = re.search(r"(?<!\d)([GDCZTK]\d{1,4})(?!\d)", t)
        train = m.group(1) if m else None
    date = _date_val(t, ("乘车日期", "出发日期", "开票日期", "日期"))
    tm = _find_val(t, [r"(?:开车时间|出发时间)[:]?(\d{1,2}[:：]\d{2})",
                       r"(?<!\d)(\d{1,2}[:：]\d{2})(?!\d)"])
    seat = _find_val(t, [r"(?:座位号|席位)[:]?([0-9A-Za-z]{1,8})"])
    station_on = _text_val(t, ("出发站", "上车站"), 10)
    station_off = _text_val(t, ("到达站", "下车站"), 10)
    if not station_on or not station_off:
        m = re.search(r"([\u4e00-\u9fa5]{2,10})[—\-~至]([\u4e00-\u9fa5]{2,10})", t)
        if m:
            station_on = station_on or m.group(1)
            station_off = station_off or m.group(2)
    # 12306 电子发票（铁路电子客票）：站名分列车次左右（“南京南站  G531  上海虹桥站”）
    if not station_on or not station_off:
        m = re.search(r"([\u4e00-\u9fa5]{2,10}站)\s*[GDCZTKSY]\d{1,5}\s*([\u4e00-\u9fa5]{2,10}站)", t)
        if m:
            station_on = station_on or m.group(1)
            station_off = station_off or m.group(2)
    # 车厢+座位号（“06车07F号”）与座位等级（“二等座”）
    seat_number = seat or ""
    if not seat_number:
        m = re.search(r"(\d{1,2})\s*车\s*(\d{1,3}[A-Fa-f]?)\s*号", t)
        if m:
            seat_number = "%s车%s号" % (m.group(1), m.group(2))
    seat_class = _find_val(t, [r"(商务座|特等座|一等座|二等座|无座|硬座|软座|硬卧|软卧|动卧|高级软卧)"])
    name = _text_val(t, ("旅客姓名", "姓名"), 6)
    user_id = _find_val(t, [r"(?:身份证号|证件号)[:]?([0-9Xx]{15,18})"])
    # 掩码身份证（“3424221994****0816”）与紧随其后的乘客姓名
    if not user_id:
        m = re.search(r"(?<!\d)(\d{10}\*{2,8}\d{3,4})(?!\d)", t)
        if m:
            user_id = m.group(1)
    if not name:
        m = re.search(r"(?<!\d)\d{10}\*{2,8}\d{3,4}\s*([\u4e00-\u9fa5]{2,6})", t)
        if m:
            name = m.group(1)
    if not tm:
        m = re.search(r"(\d{1,2}[:：]\d{2})\s*开", t)
        if m:
            tm = m.group(1)
    total = _money_val(t, ("票价", "金额", "合计"))
    if not number:
        # 数电铁路票字体缺失（标签渲染成□）时，20 位号码兜底
        m = re.search(r"(?<!\d)(\d{20})(?!\d)", t)
        number = m.group(1) if m else None
    if not total:
        # “￥ 241. 00”小数点后带空格的兜底
        m = re.search(r"[￥¥]\s*([0-9][\d,]*)\.\s*([0-9]{2})", t)
        if m:
            total = "%s.%s" % (m.group(1).replace(",", ""), m.group(2))
    if not total:
        # 数电铁路票标签全部渲染成□时，票价呈 ":384.00" 形式
        m = re.search(r"(?<!\d):([0-9][\d,]*)\.\s*([0-9]{2})(?!\d)", t)
        if m:
            total = "%s.%s" % (m.group(1).replace(",", ""), m.group(2))
    if not date:
        # 数电铁路票 ":20260703" 无分隔日期；先把 20 位号码剔除再找，避免误截
        t2 = re.sub(r"\d{20}", "", t)
        m = re.search(r"(20\d{2})(0[1-9]|1[0-2])([0-2][0-9]|3[01])", t2)
        if m:
            date = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "TrainNumber", train)
    _put(res, "StationGeton", station_on)
    _put(res, "StationGetoff", station_off)
    _put(res, "Seat", seat_class)
    _put(res, "SeatNumber", seat_number)
    _put(res, "Time", tm)
    _put(res, "UserName", name)
    _put(res, "UserId", user_id)
    # 铁路电子客票票面含“购买方名称”（2026-11-24）
    _put(res, "BuyerCompany", _text_val(t, ("购买方名称", "购方名称", "买方名称"), 40))
    _put(res, "SerialNumber", number)
    _put(res, "GateNumber", _find_val(t, [r"(?:检票口)[:]?([0-9A-Za-z\-]{1,8})"]))
    return res


def _extract_plane(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10506"}
    number = _find_val(t, [r"(?:电子客票号码|票号|行程单号|发票号码)[:]?([0-9]{6,24})"])
    date = _date_val(t, ("填开日期", "乘机日期", "日期"))
    user_name = _text_val(t, ("旅客姓名", "姓名"), 6)
    user_id = _find_val(t, [r"(?:身份证号|证件号)[:]?([0-9Xx]{15,18})"])
    total = _money_val(t, ("合计", "总金额", "金额"))
    if not total:
        # 航空行程单列序错位（“其他税费合计至:”后接票价）时，取最后一个货币代码金额=合计（2026-11-24）
        vals = re.findall(r"(?:CNY|RMB)\s*([0-9][0-9,]*\.?[0-9]{0,2})", t)
        if vals:
            total = _money(vals[-1])
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "UserName", user_name)
    _put(res, "UserId", user_id)
    _put(res, "Fare", _money_val(t, ("票价",)))
    _put(res, "Tax", _money_val(t, ("税额",)))
    _put(res, "Insurance", _money_val(t, ("保险费", "保险")))
    _put(res, "FuelSurcharge", _money_val(t, ("燃油附加费", "燃油费")))
    _put(res, "CaacDevelopmentFund", _money_val(t, ("民航发展基金", "民航基金")))
    _put(res, "AgentCode", _text_val(t, ("销售单位代号", "代理人代码"), 20))
    _put(res, "CheckCode", _text_val(t, ("验真码", "校验码"), 20))
    _put(res, "IssueBy", _text_val(t, ("填开单位", "销售单位"), 30))
    return res


def _hm_time(t: str, labels) -> str:
    """上车/下车时间。点阵出租车票的坑（2026-11-25 滨州票/陕西票）：
    冒号被读成 8（19812=19:12、28813=20:13）；冒号丢失（1912）；0↔8 混淆（88:57→08:57）；
    折痕错位时值可能排在标签前（08:19/10:07 在「上车」标签之前）。
    无效小时（>23 且无法纠正）返回空串，绝不回填错误时间。"""
    for label in labels:
        m0 = re.search(label, t)
        if not m0:
            continue
        # 全部加 (?<!\d)/(?!\d) 边界：否则 "08157" 会被裸 4 位模式从中间咬成 81+57（→01:57 错值）
        pats = [r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)",   # 08:51 / 88:57
                r"(?<!\d)(\d{2})[1-9](\d{2})(?!\d)",           # 19812=19:12 / 08157=08:57（冒号印成数字）
                r"(?<!\d)(\d{2})(\d{2})(?!\d)"]                # 1912

        # 先标签后 12 字符（首个有效匹配）；无效再向前 30 字符，取离标签最近的（折痕错位版式）
        for seg, pick_closest in ((t[m0.end(): m0.end() + 12], False),
                                  (t[max(0, m0.end() - 30): m0.end()], True)):
            for pat in pats:
                best = None
                for m in re.finditer(pat, seg):
                    got = _hm_ok(m.group(1), m.group(2))
                    if got:
                        best = got
                        if not pick_closest:
                            break
                if best:
                    return best
    return ""


def _hm_ok(hh: str, mm: str):
    """时间校验并纠正 0↔8（点阵 0 常被识成 8：28813 的 28 → 20），失败返回 None。"""
    try:
        if 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59:
            return "%s:%s" % (hh, mm)
        for i, ch in enumerate(hh):
            if ch == "8":
                h2 = hh[:i] + "0" + hh[i + 1:]
                if 0 <= int(h2) <= 23 and 0 <= int(mm) <= 59:
                    return "%s:%s" % (h2, mm)
    except ValueError:
        return None
    return None


def _first_two_times(t: str):
    """按出现顺序取前两个时间值。适配两种点阵版式：
    ① 标签在上、值在下（上车：
01:34）；② **值在上、标签在下**（01:34
上车：，济钢/济南票）。
    位置法在版式②会把「下一个标签的值」当成本字段的值，只能按序号配对（2026-11-26）。"""
    vals = []
    pat = r"(?<!\d)(?:(\d{1,2})\s*[:：]\s*(\d{2})|(\d{2})[1-9](\d{2}))(?!\d)"
    for m in re.finditer(pat, t):
        hh = m.group(1) or m.group(3)
        mm = m.group(2) or m.group(4)
        v = _hm_ok(hh, mm)
        if v and v not in vals:
            vals.append(v)
        if len(vals) >= 2:
            break
    return vals


def _extract_taxi(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10500"}
    # 标签与值之间允许少量噪声/换行（陕西票：发票代码:郑票\n161002518100，2026-11-25）
    code = _find_val(t, [r"发票代码[:：]?\s*[^\d]{0,6}(\d{10,12})"])
    number = _find_val(t, [r"发票号码[:：]?\s*[^\d]{0,6}(\d{6,20})"])
    if not number:
        # 部分出租车票代码+号码不带标签（如广州票：144012070349 28246668）
        m = re.search(r"(?<!\d)(1[0-9]{11})\D{0,6}(\d{7,8})(?!\d)", t)
        if m:
            code = code or m.group(1)
            number = m.group(2)
    if not number:
        # 部分出租车票无“发票号码”，只有“证号”（如湖北客运出租车票）
        m = re.search(r"证号[:：]?\s*([0-9]{5,12})", t)
        if m:
            number = m.group(1)
    date = _date_val(t, ("日期", "开票日期"))
    if not date:
        # 点阵出租车票：0 打印不全常被识成 8（日期:2825-18-12→2025-10-12）；
        # 且标签与值常被拆成两行，需 \s* 跨行（2026-11-25 滨州票）
        m = re.search(r"日期[:：]?\s*(\d{2,4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})", t)
        if m:
            y, mo, d = m.group(1), m.group(2), m.group(3)
            if len(y) == 2:
                y = "20" + y
            elif len(y) == 3:
                y = "2" + y
            elif len(y) == 4 and y[1] in "89":
                y = y[0] + "0" + y[2:]
            if int(mo) > 12 and len(mo) == 2 and mo[1] == "8":
                mo = "10"
            try:
                if 2000 <= int(y) <= 2099 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
                    date = "%s-%02d-%02d" % (y, int(mo), int(d))
            except ValueError:
                pass
    if not date:
        # 点阵/滚轮打印年份常缺首位（“日期026年10月08日”→2026-10-08）（2026-11-24）
        m = re.search(r"日期[:：]?\s*(\d{2,4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})", t)
        if m:
            y = m.group(1)
            y = ("20" + y) if len(y) == 2 else (("2" + y) if len(y) == 3 else y)
            date = "%04d-%02d-%02d" % (int(y), int(m.group(2)), int(m.group(3)))
    if not date:
        # 点阵日期行淡墨：增强/裁带重 OCR 后常缺「年」字且 0 误读成 8、月日位数膨胀
        # （202689月298 / 2026889月298 → 2026-09-29）（2026-11-25 陕西票）
        # 裁带取的是「标签右侧」时文本里没有「日期」二字，故末尾再允许无标签形态
        for pat in (r"日期[:：]?\s*[^\d]{0,6}(\d{4})(\d{1,3})月(\d{1,3})",
                    r"(?<!\d)(20\d{2})(\d{1,3})月(\d{1,3})"):
            m = re.search(pat, t)
            if not m:
                continue
            y = m.group(1)
            if len(y) == 4 and y[1] == "8":
                y = y[0] + "0" + y[2:]
            mo = _fix_dm_num(m.group(2), 12)
            d = _fix_dm_num(m.group(3), 31)
            if mo and d and 2000 <= int(y) <= 2099:
                date = "%s-%02d-%02d" % (y, mo, d)
                break
    total = _money_val(t, ("金额", "合计", "车费"))
    if not total:
        # 值在上、标签在下版式：金额印在「金额：」之前（2026-11-26 济南票 20.00元）
        m0 = re.search(r"金额", t)
        if m0:
            backward = t[max(0, m0.start() - 24): m0.start()]
            mb = re.search(r"(\d{1,5}(?:\.\d{1,2})?)\s*(?:元|¥|￥)?$", backward.strip())
            if mb:
                total = _money(mb.group(1))
    if not total:
        # 部分出租车票读序颠倒（金额值在标签之前），直接取首个 ￥ 金额
        m = re.search(r"[￥¥]\s*(\d{1,7}(?:\.\d{1,2})?)", t)
        if m:
            total = m.group(1)
    plate = None
    # 先定位「车号」标签拿省简称与位置；号码可在标签后（正常），也可在标签前（折痕错位，2026-11-25 滨州票）
    ml = re.search(r"车号[:：]?\s*([\u4e00-\u9fa5])?", t)
    prov = (ml.group(1) or "") if ml else ""
    if ml:
        m = re.search(r"([A-Z0-9][A-Z0-9·.\-]{2,6}[A-Z0-9])(?![0-9A-Z])", t[ml.end(): ml.end() + 30])
        if m and re.search(r"[A-Z]", m.group(1)) and re.search(r"[0-9]", m.group(1)):
            plate = prov + m.group(1)
    if not plate and ml:
        # 前后窗口找「字母+数字混合」的代码块，排除纯数字（电话 04361222）与纯字母（TAXI/INVOICE）
        for seg in (t[ml.end(): ml.end() + 60], t[max(0, ml.start() - 60): ml.start()]):
            for cand in re.findall(r"([A-Z0-9·.\-]{4,8})(?![0-9A-Z])", seg):
                if re.search(r"[A-Z]", cand) and re.search(r"[0-9]", cand):
                    plate = prov + cand
                    break
            if plate:
                break
    if not plate:
        plate = _text_val(t, ("车牌号", "车牌"), 20)
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    # 时间按「序号配对」而不是位置：兼容 标签在下/值在上 的对调版式（2026-11-26 济南票）
    _tvals = _first_two_times(t)
    geton = _tvals[0] if len(_tvals) >= 1 else ""
    getoff = _tvals[1] if len(_tvals) >= 2 else ""
    # 序号配对取不到时回退旧的位置法（低质照片上位置法偶有命中，2026-11-26 守门修复退化）
    if not geton:
        geton = _hm_time(t, ("上车时间", "上车"))
    if not getoff:
        getoff = _hm_time(t, ("下车时间", "下车"))
    if geton and getoff and geton == getoff:
        getoff = ""
    _put(res, "TimeGeton", geton)
    _put(res, "TimeGetoff", getoff)
    mileage = None
    m0 = re.search(r"里程", t)
    if m0:
        # ① 单位后缀优先（km/公里/m），折痕错位时单位值可能落在标签前后 ±60 字符。
        # 注意 [ \t]{0,3} 不跨行、不带单字「里」——否则「09:47 里程」「2.80\n里程」会误配（2026-11-25）
        around = t[max(0, m0.start() - 60): m0.end() + 60]
        mu = re.search(r"(\d{1,3}(?:\.\d{1,3})?)[ \t]{0,3}(?:[Kk][Mm]|公里|千米|[Mm])", around)
        if mu:
            mileage = mu.group(1)
        else:
            # ② 标签后首个数字，但排除「时:分」形态（等候 01:03:33 因错位跟在里程标签后）
            mv = re.search(r"(\d{1,3}(?:\.\d{1,3})?)(?![\d:])", t[m0.end(): m0.end() + 30])
            if mv:
                after = t[m0.end() + mv.end(): m0.end() + mv.end() + 2]
                if not re.match(r"\s*[:：]", after):
                    mileage = mv.group(1)
    # 无「里程」标签时（标签被打碎成「业程」等）按单位模式兜底：全文找 数字+km/公里/千米
    if not mileage:
        mu = re.search(r"(\d{1,3}(?:\.\d{1,3})?)\s*(?:[Kk][Mm]|公里|千米)", t)
        if mu:
            mileage = mu.group(1)
    # 点阵里程丢小数点（3.2公里→32公里）：无小数且明显大于金额时左移一位（2026-11-25）
    if mileage and "." not in mileage:
        try:
            mv = float(mileage)
            av = float(total) if total else 0.0
            if mv >= 10 and av > 0 and mv > av:
                mileage = str(mv / 10)
        except ValueError:
            pass
    _put(res, "Mileage", mileage)
    _put(res, "Place", _text_val(t, ("乘车地点", "上下车地点", "地点"), 30))
    _put(res, "LicensePlate", plate)
    _put(res, "Surcharge", _money_val(t, ("附加费",)))
    return res


def _extract_toll(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10507"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"发票号码[:]?([0-9]{6,20})"])
    date = _date_val(t, ("日期", "开票日期", "开票时间"))
    total = _money_val(t, ("金额", "合计", "通行费"))
    if not total:
        # “发票金额：15.0元”版式（通行费电子行程单，2026-11-24）
        m = re.search(r"发票金额[:：]?\s*[¥￥]?\s*([0-9][0-9,]*\.?[0-9]{0,2})", t)
        if m:
            total = _money(m.group(1))
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "BuyerCompany", _text_val(t, ("发票抬头", "抬头"), 40))
    _put(res, "Time", _find_val(t, [r"(?:时间)[:]?(\d{1,2}[:：]\d{2})"]))
    # “入出口：安徽雍镇站⇌武功”合并标签（2026-11-25 陕西票）：按连接符拆成入口/出口，
    # 避免“出口”子串匹配把两站全塞进出口
    entrance = None
    exit_v = None
    m = re.search(r"入出口[:：]?\s*([^\n\r]{2,40})", t)
    if m:
        seg = re.split(r"车型", m.group(1))[0]
        cleaned = [p.strip(" :：=~-—") for p in re.split(r"\s*[=⇌→⇔~]{1,2}\s*", seg)]
        cleaned = [p for p in cleaned if p]
        if cleaned:
            entrance = cleaned[0]
            if len(cleaned) > 1:
                exit_v = cleaned[1]
    if not entrance:
        entrance = _text_val(t, ("入口站", "入口"), 20)
    if not exit_v:
        exit_v = _text_val(t, ("出口站", "出口"), 20)
    _put(res, "Entrance", entrance)
    _put(res, "Exit", exit_v)
    # 票面“车型：一客”→插件 ri_cartype（车类）字段；映射缺失时插件会忽略，无害
    _put(res, "CarType", _text_val(t, ("车型",), 12))
    _put(res, "HighwayFlag", "1" if ("高速" in t or "高速公路" in t) else "")
    return res


def _extract_vehicle(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10104"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"发票号码[:]?([0-9]{6,20})"])
    date = _date_val(t, ("开票日期", "日期"))
    total = _money_val(t, ("价税合计", "合计", "金额"))
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "TotalTaxPrice", _money_val(t, ("税额",)))
    _put(res, "TotalPriceNoTax", _money_val(t, ("金额", "不含税金额")))
    _put(res, "InvoiceCompany", _text_val(t, ("销售方名称", "销方名称"), 40))
    _put(res, "TaxpayerCode", _find_val(t, [r"(?:销售方|销方)(?:纳税人识别号|统一社会信用代码)[:]?([0-9A-Za-z]{15,20})"]))
    _put(res, "BuyerCompany", _text_val(t, ("购买方名称", "购方名称"), 40))
    _put(res, "BuyerTaxCode", _find_val(t, [r"(?:购买方|购方)(?:纳税人识别号|统一社会信用代码)[:]?([0-9A-Za-z]{15,20})"]))
    _put(res, "MachineCode", _find_val(t, [r"(?:机打代码)[:]?([0-9]{10,20})"]))
    _put(res, "MachineNumber", _find_val(t, [r"(?:机打号码)[:]?([0-9]{6,20})"]))
    _put(res, "CarType", _text_val(t, ("车辆类型",), 20))
    _put(res, "CarModel", _text_val(t, ("厂牌型号", "车辆型号"), 30))
    _put(res, "CarEngineCode", _text_val(t, ("发动机号码", "发动机号"), 20))
    _put(res, "CarCode", _text_val(t, ("车辆识别代号", "车架号"), 30))
    _put(res, "CertificateNumber", _text_val(t, ("完税凭证号码", "完税证明"), 30))
    _put(res, "TaxAuthorities", _text_val(t, ("主管税务机关", "税务机关"), 30))
    _put(res, "Issuer", _text_val(t, ("开票人",), 10))
    _put(res, "Address", _text_val(t, ("地址",), 40))
    _put(res, "Phone", _text_val(t, ("电话",), 20))
    _put(res, "Account", _text_val(t, ("账号", "开户银行"), 40))
    _put(res, "Tonnage", _text_val(t, ("吨位",), 10))
    return res


def _extract_used_vehicle(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "10105"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"发票号码[:]?([0-9]{6,20})"])
    date = _date_val(t, ("开票日期", "日期"))
    total = _money_val(t, ("价税合计", "合计", "金额"))
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "InvoiceCompany", _text_val(t, ("销售方名称", "销方名称"), 40))
    _put(res, "TaxpayerCode", _find_val(t, [r"(?:销售方|销方)(?:纳税人识别号|统一社会信用代码)[:]?([0-9A-Za-z]{15,20})"]))
    _put(res, "BuyerCompany", _text_val(t, ("购买方名称", "购方名称"), 40))
    _put(res, "BuyerTaxCode", _find_val(t, [r"(?:购买方|购方)(?:纳税人识别号|统一社会信用代码)[:]?([0-9A-Za-z]{15,20})"]))
    _put(res, "CarType", _text_val(t, ("车辆类型",), 20))
    _put(res, "CarModel", _text_val(t, ("厂牌型号", "车辆型号"), 30))
    _put(res, "LicensePlate", _text_val(t, ("车牌号", "车牌"), 20))
    _put(res, "RegistrationNumber", _text_val(t, ("登记证号", "登记编号"), 30))
    _put(res, "MachineCode", _find_val(t, [r"(?:机打代码)[:]?([0-9]{10,20})"]))
    _put(res, "MachineNumber", _find_val(t, [r"(?:机打号码)[:]?([0-9]{6,20})"]))
    _put(res, "Issuer", _text_val(t, ("开票人",), 10))
    return res


_CN_DIGITS = {"零": 0, "壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6,
              "柒": 7, "捌": 8, "玖": 9, "一": 1, "二": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_amount(s: str) -> str:
    """大写金额转数字：壹佰元整→100.00，伍佰陆拾壹圆伍角整→561.50。"""
    if not re.search(r"[圆元]", s):
        return ""
    int_txt = re.split(r"[圆元]", s)[0]

    def parse_int(t: str) -> int:
        result, cur = 0, 0
        for ch in t:
            if ch in _CN_DIGITS:
                cur = _CN_DIGITS[ch]
            elif ch in ("拾", "十"):
                result += (cur or 1) * 10
                cur = 0
            elif ch in ("佰", "百"):
                result += (cur or 1) * 100
                cur = 0
            elif ch in ("仟", "千"):
                result += (cur or 1) * 1000
                cur = 0
            elif ch == "万":
                result = (result + cur) * 10000
                cur = 0
        return result + cur

    total = float(parse_int(int_txt))
    jiao = re.search(r"([零壹贰叁肆伍陆柒捌玖])角", s)
    fen = re.search(r"([零壹贰叁肆伍陆柒捌玖])分", s)
    if jiao:
        total += 0.1 * _CN_DIGITS.get(jiao.group(1), 0)
    if fen:
        total += 0.01 * _CN_DIGITS.get(fen.group(1), 0)
    return "%.2f" % total if total > 0 else ""


def _extract_quota(text: str, lines: List[Line]) -> List[dict]:
    """定额发票；支持一图多张（拼图）、大写金额与无标签裸代码/号码行（湖南客运定额）。"""
    t = _norm(text)
    res = {"type": "10200"}
    code = _find_val(t, [r"发票代码[:]?([0-9]{10,12})"])
    number = _find_val(t, [r"发票号码[:]?([0-9]{6,20})"])
    total = _money_val(t, ("金额", "合计", "票价"))
    if not total:
        m = re.search(r"[零壹贰叁肆伍陆柒捌玖拾佰仟万一二三四五六七八九十百]{2,}[圆元][整角分零壹贰叁肆伍陆柒捌玖]*", t)
        if m:
            total = _cn_amount(m.group(0))
    _put(res, "InvoiceCode", code)
    _put(res, "InvoiceNumber", number)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)

    # 一图多张定额票：按行收集所有 发票代码/号码/金额，按 y 最近配对成多条结果。
    # 湖南通用客运定额发票的代码/号码是裸数字行（无标签），一并收集（2026-11-25 用户两票拼图）
    code_ys, num_ys, amt_ys = [], [], []
    for l in lines:
        ln = _norm(l.text)
        s = ln.strip()
        for m in re.finditer(r"发票代码[:：]?\s*([0-9]{10,12})", ln):
            code_ys.append((m.group(1), l.yc))
        for m in re.finditer(r"发票号码[:：]?\s*([0-9]{6,20})", ln):
            num_ys.append((m.group(1), l.yc))
        for m in re.finditer(r"[零壹贰叁肆伍陆柒捌玖拾佰仟万一二三四五六七八九十百]{2,}[圆元][整角分零壹贰叁肆伍陆柒捌玖]*", ln):
            v = _cn_amount(m.group(0))
            if v:
                amt_ys.append((v, l.yc))
        for m in re.finditer(r"(?:金额|￥|¥)\s*[:：]?\s*(\d{1,7}(?:\.\d{1,2})?)", ln):
            amt_ys.append((m.group(1), l.yc))
        if re.fullmatch(r"[0-9]{10,12}", s):
            code_ys.append((s, l.yc))
        elif re.fullmatch(r"[0-9]{8}", s):
            num_ys.append((s, l.yc))

    def _dedup(pairs):
        seen = set()
        out = []
        for v, y in sorted(pairs, key=lambda x: x[1]):
            if v not in seen:
                seen.add(v)
                out.append((v, y))
        return out

    uniq_nums = _dedup(num_ys)
    uniq_codes = _dedup(code_ys)
    uniq_amts = sorted(amt_ys, key=lambda x: x[1])
    if not uniq_nums:
        return [res]

    def _pick(cands, y):
        return cands[0][0] if cands else ""

    def _pair(cands, anchors):
        """候选与锚点配对：数量相等时按 y 序一一对应（上下票各一张、y 区间分离）；
        数量不等时退化为按 y 最近（2026-11-25 修复金额行距号码行远近干扰最近邻的问题）。"""
        if not cands:
            return [""] * len(anchors)
        if len(cands) == len(anchors):
            return [c[0] for c in cands]
        return [min(cands, key=lambda c: abs(c[1] - ay[1]))[0] for ay in anchors]

    if len(uniq_nums) <= 1:
        # 单张：标签值优先，缺失时用裸数字行兜底
        n, ny = uniq_nums[0] if uniq_nums else (number, 0)
        if not res.get("InvoiceNumber") and n:
            res["InvoiceNumber"] = n
        if not res.get("InvoiceCode"):
            c = _pick(uniq_codes, ny)
            if c:
                res["InvoiceCode"] = c
        if not res.get("Amount") and uniq_amts:
            a = _pick(uniq_amts, ny)
            res["Amount"] = a
            res["TotalPrice"] = a
        return [res]

    # 多张：号码为锚；代码/金额与号码数量相等时按 y 序一一配对，否则取 y 最近
    num_values = [n for n, _ in uniq_nums]
    code_vals = _pair(uniq_codes, uniq_nums)
    amt_vals = _pair(uniq_amts, uniq_nums)
    items = []
    for i, n in enumerate(num_values):
        it = {"type": "10200"}
        it["InvoiceNumber"] = n
        if code_vals[i]:
            it["InvoiceCode"] = code_vals[i]
        if amt_vals[i]:
            it["Amount"] = amt_vals[i]
            it["TotalPrice"] = amt_vals[i]
        items.append(it)
    log.info("quota multi-ticket: %d tickets", len(items))
    return items


def _extract_itinerary(text: str, lines: List[Line]) -> dict:
    t = _norm(text)
    res = {"type": "20105"}
    date = _date_val(t, ("日期", "行程日期", "申请时间"))
    total = _money_val(t, ("合计", "金额", "总金额"))
    _put(res, "Title", _text_val(t, ("行程单", "服务名称"), 40))
    _put(res, "InvoiceDate", date)
    _put(res, "Amount", total)
    _put(res, "TotalPrice", total)
    _put(res, "DateStart", _date_val(t, ("开始日期",)))
    _put(res, "DateEnd", _date_val(t, ("结束日期",)))
    _put(res, "Phone", _find_val(t, [r"(?:手机号|电话)[:]?(1[3-9]\d{9})"]))

    # 行程明细行（20105_D 模板键）→ ddid_origin/destination/price/city/upcardate/cartype/mileage（2026-11-25）
    items = []
    # ① 优先用 OCR 行坐标重建表格行（Paddle 常把每个单元格识别成独立 Line）
    if lines:
        anchors = [l for l in lines if re.search(r"20\d{2}-\d{2}-\d{2}\s*\d{1,2}:\d{2}", l.text)]
        for a in anchors:
            band = sorted([l for l in lines if abs(l.yc - a.yc) <= 16], key=lambda l: l.x1)
            if len(band) < 3:
                continue
            cells = [l.text.strip() for l in band if l.text.strip()]
            time_cell = a.text.strip()
            amount = ""
            for c in reversed(cells):
                m = re.search(r"(\d+(?:\.\d{1,2})?)\s*元", c) or re.search(r"^(\d+\.\d{2})$", c)
                if m:
                    amount = m.group(1)
                    break
            if not amount:
                continue
            try:
                idx_t = next(i for i, l in enumerate(band) if l is a)
            except StopIteration:
                idx_t = 0
            left = [l.text.strip() for l in band[:idx_t] if l.text.strip()]
            right = [l.text.strip() for l in band[idx_t + 1:] if l.text.strip() and l.text.strip() != amount
                     and not re.fullmatch(r"\d+(?:\.\d{1,2})?\s*元?", l.text.strip())]
            car_type = left[-1] if left else ""
            city = right[0] if right else ""
            origin = right[1] if len(right) > 1 else ""
            dest = " ".join(right[2:]) if len(right) > 2 else ""
            mileage = ""
            mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:公里|km|KM)", " ".join(cells))
            if mm:
                mileage = mm.group(1)
            items.append({
                "station_geton": origin, "station_getoff": dest, "total": amount,
                "city": city, "time_geton": time_cell, "car_type": car_type,
                "mileage": mileage, "remark": "",
            })
    # ② 文本行形态（PDF 文本层）兜底
    for raw in (text or "").splitlines():
        if items:
            break
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"^(\d{1,3})\s+(\S.*)$", s)
        if not m:
            continue
        body = m.group(2)
        tm = re.search(r"(20\d{2}-\d{2}-\d{2})\s+(\d{1,2}:\d{2})", body)
        if not tm:
            continue
        amounts = re.findall(r"(\d+(?:\.\d{1,2})?)\s*元", body) or re.findall(r"(\d+\.\d{2})\b", body)
        if not amounts:
            continue
        time_on = "%s %s" % (tm.group(1), tm.group(2))
        head = body[:tm.start()].strip()
        tail = body[tm.end():]
        tail_wo_amt = re.sub(r"\d+(?:\.\d{1,2})?\s*元?\s*$", "", tail).strip()
        segs = [x for x in re.split(r"\s{1,}", tail_wo_amt) if x]
        heads = [x for x in re.split(r"\s{1,}", head) if x]
        items.append({
            "station_geton": segs[1] if len(segs) > 1 else "",
            "station_getoff": " ".join(segs[2:]) if len(segs) > 2 else "",
            "total": amounts[-1],
            "city": segs[0] if segs else "",
            "time_geton": time_on,
            "car_type": heads[-1] if heads else "",
            "mileage": "",
            "remark": "",
        })
    if items:
        res["InvoicesDetail"] = items
        if not res.get("Amount"):
            _put(res, "Amount", items[0].get("total"))
            _put(res, "TotalPrice", items[0].get("total"))
    return res


_ITIN_MASK_PAT = re.compile(r"\d{3,6}\*{2,}\d{3,4}")
_ITIN_VEHICLE_WORDS = ("出租车", "网约车", "客运", "汽车", "火车", "高铁", "动车", "列车", "飞机", "地铁", "公交")


def _itinerary_like(line: str) -> bool:
    """全电客运发票的「出行人」区块：表头行与取值行都不该进备注/明细（2026-11-25 用户反馈）。"""
    if any(k in line for k in ("出行人", "有效身份证件号", "出发地", "到达地", "交通工具")):
        return True
    if _ITIN_MASK_PAT.search(line):
        return True
    # 取值行：日期 + 中文地名 + 结尾交通工具词
    if re.search(r"20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}", line):
        tail = line.strip()
        if tail.endswith(_ITIN_VEHICLE_WORDS) and re.search(r"[\u4e00-\u9fa5]{2,}", tail):
            return True
    return False


def _extract_pdf_invoice(text: str) -> Optional[dict]:
    # 财政电子票据用「票据号码/票据代码」，与税务发票一并纳入文本层解析（2026-11-24）
    # 入口检查用去空白文本：OCR/pdftotext 常把标签拆成“发 票 号 码”
    flat_in = re.sub(r"\s+", "", text or "")
    if not flat_in or ("发票号码" not in flat_in and "票据号码" not in flat_in):
        return None

    lines = [line.rstrip() for line in text.splitlines()]

    def first(pattern: str) -> str:
        match = re.search(pattern, text)
        return match.group(1).strip() if match else ""

    # 2026-11-24：部分票种（江苏通行费行程单等）标签与数字间只有空格、无冒号
    number = first(r"发票号码\s*[:：]?\s*([0-9]{8,20})") or first(r"票据号码\s*[:：]?\s*([0-9]{8,20})")
    if not number:
        # 标签被排版拆字（“发 票 号 码：…”）时用去空白文本兜底
        flat0 = re.sub(r"\s+", "", text)
        m0 = re.search(r"(?:发票号码|票据号码)[:：]?(?:20\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2})?([0-9]{8,20})", flat0)
        number = m0.group(1) if m0 else ""
    if not number:
        return None

    date = ""
    match = re.search(r"开票日期[:：]\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", text)
    if match:
        date = "%s-%02d-%02d" % (match.group(1), int(match.group(2)), int(match.group(3)))
    else:
        date = first(r"开票日期[:：]\s*(\d{4}-\d{2}-\d{2})")
    if not date:
        # 标签被拆字（“开 票 日 期”）时用去空白文本兜底（2026-11-24）
        flat_d = re.sub(r"\s+", "", text)
        m = re.search(r"(?:开票日期|开票时间|业务日期)[^0-9]{0,10}(\d{4})[年\-/.](\d{1,2})[月\-/.](\d{1,2})", flat_d)
        if m:
            date = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    if not date:
        # 京东系导出专票：开票日期: 发票号码: <20位号码><开票日期> 全部粘连（2026-11-26 专票合并 46 例）
        flat_d2 = re.sub(r"\s+", "", text)
        m = re.search(r"发票号码\s*[:：]?\s*\d{8,20}(\d{4})年(\d{1,2})月(\d{1,2})日", flat_d2)
        if m:
            date = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))

    code = first(r"发票代码\s*[:：]?\s*([0-9]{10,12})") or first(r"票据代码\s*[:：]?\s*([0-9]{6,12})")
    if not code:
        flat1 = re.sub(r"\s+", "", text)
        m1 = re.search(r"(?:发票代码|票据代码)[:：]?([0-9]{6,12})", flat1)
        code = m1.group(1) if m1 else ""
    check_code = first(r"校验码[:：]\s*([0-9]{6,20})")

    buyer = seller = ""
    for line in lines:
        if "名称" in line:
            # 同一行两个 名称:：中间可有 销/售 分隔（pdftotext 版式），也可直接相连
            # （PyMuPDF 版式「…有限公司名称: 浙江壳牌燃油有限公司」，2026-11-25 油补发票第 11 页）
            match = re.search(r"名\s*称\s*[:：]\s*(.+?)\s*(?:[销售]\s*)?名\s*称\s*[:：]\s*(.+)", line)
            if match:
                buyer = match.group(1).strip()
                seller = match.group(2).strip()
                break
    if not buyer:
        names = re.findall(r"名\s*称\s*[:：]\s*([^\n]+)", text)
        if len(names) >= 2:
            buyer = names[0].strip()
            seller = names[1].strip()
        elif names:
            buyer = names[0].strip()
        # 兜底值里粘连了第二个 名称: 时拆开
        m2 = re.match(r"(.+?)名\s*称\s*[:：]\s*(.+)", buyer)
        if m2:
            buyer, seller = m2.group(1).strip(), seller or m2.group(2).strip()
    # 财政票据：交款人 / 收款单位（2026-11-24 新增）；通行费行程单用“购方名称”
    if not buyer:
        m = re.search(r"交款人[:：]\s*([^\r\n]+?)\s*(?:开票日期|交款人统一|校验码|$)", text)
        if m:
            buyer = m.group(1).strip()
    if not buyer:
        m = re.search(r"购方名称\s*[:：]?\s*([\u4e00-\u9fa5（）()A-Za-z0-9]{4,40}(?:公司|中心|局|厂|店|站))", text)
        if m:
            buyer = m.group(1).strip()
    if not seller:
        m = re.search(r"收款单位[:：]?\s*[（(]章[)）]?\s*([^\r\n]+?)\s*(?:复核|收款人|开票人|备注|$)", text)
        if m:
            seller = m.group(1).strip()
    # 销售方名称尾部混入备注（如“车牌号：…”）时截断；仅清理首尾空白/冒号与纯标点噪声
    seller = re.split(r"\s{2,}|车牌号|车 牌|备 注", seller)[0].strip(" ：:")
    if not re.search(r"[\u4e00-\u9fa5A-Za-z0-9]", seller):
        seller = ""
    buyer = buyer.strip(" ：:") or ""

    tax_ids = re.findall(r"统一社会信用代码/纳税人识别号[:：]\s*([0-9A-Za-z]{15,24})", text)
    buyer_tax = tax_ids[0] if len(tax_ids) > 0 else ""
    seller_tax = tax_ids[1] if len(tax_ids) > 1 else ""

    items = []
    in_table = False
    tax_rate = ""
    header_cols = ""

    def _rate_like(tok: str) -> bool:
        # 支持 6% / 0.06（小数税率）/ 免税占位 *（2026-11-25）
        if re.fullmatch(r"\d{1,3}(\.\d+)?%", tok) or tok in ("不征税", "免税", "***", "*", "**"):
            return True
        return bool(re.fullmatch(r"0\.\d{1,4}", tok))

    def _amount_like(tok: str) -> bool:
        # 单价常为多位小数（如 1381.18811881188），只认两位会让单价为空（插件单价必填，2026-11-25）
        return bool(re.fullmatch(r"-?[0-9,]+(?:\.\d+)?", tok))

    def _date_like(tok: str) -> bool:
        return bool(_DATE_RANGE_PAT.search(tok) or re.fullmatch(r"20\d{6}", tok))

    for line in lines:
        stripped = line.strip()
        # 表头：VAT「项目名称 …」；部分通行费票用「货物或应税劳务、服务名称 …」
        # pdftotext 常把表头拆字（“项 目名称”“单 位”），用去空白文本判定（2026-11-25）
        probe = _norm(stripped)
        if (("项目名称" in probe or "货物或应税劳务" in probe or "服务名称" in probe)
                and "金" in probe and (
                "税" in probe or "数量" in probe or "标准" in probe or "单位" in probe)):
            in_table = True
            header_cols = _norm(stripped)
            continue
        if in_table:
            if re.match(r"^合\s*计", stripped) or "价税合计" in stripped or "金额合计" in stripped \
                    or "（小写）" in stripped or "(小写)" in stripped:
                in_table = False
                continue
            # 财政票据表格：只认“项目编码(4+位数字) 名称 …”的行，其他非空行视为表格结束（2026-11-25）
            if stripped and header_cols and "项目编码" in header_cols and not re.match(r"^\d{4,}", stripped):
                in_table = False
                continue
            if not stripped or "¥" in stripped:
                continue
            tokens = [t.strip() for t in re.split(r"\s{2,}", stripped) if t.strip()]
            if not tokens:
                continue
            # 免税票面用 * 占位税率/税额，末端占位不参与金额解析（2026-11-25）
            while len(tokens) > 1 and tokens[-1] in ("*", "**", "***"):
                tokens = tokens[:-1]
            # 税率识别：显式百分号/免税占位优先于小数形式——
            # 税额 0.99 会被误当小数税率（0.06 格式）导致税率=99%、金额清空（2026-11-25 用户反馈）
            rate_tok = next((t for t in reversed(tokens)
                             if re.fullmatch(r"\d{1,3}(\.\d+)?%", t)
                             or t in ("不征税", "免税", "***", "*", "**")), "")
            if not rate_tok:
                rate_tok = next((t for t in reversed(tokens) if _rate_like(t)), "")
            if rate_tok:
                idx = len(tokens) - 1 - tokens[::-1].index(rate_tok)
                after = tokens[idx + 1:]
                before = tokens[:idx]
                rate = rate_tok
                tax_amount = after[0] if after and _amount_like(after[0]) else ""
            else:
                before = tokens
                rate = ""
                tax_amount = ""
            # 表头列检测：通行费等票种没有 数量/单价/规格/单位 列；财政票据用“标准”代替“单价”
            has_spec = "规格型号" in header_cols if header_cols else True
            has_unit = "单位" in header_cols if header_cols else True
            has_price = ("单价" in header_cols or "标准" in header_cols) if header_cols else True
            has_qty = "数量" in header_cols if header_cols else True
            nums = []
            while before and len(nums) < 3:
                last = before[-1]
                if _date_like(last):
                    break
                if not _amount_like(last):
                    break
                nums.append(last.replace(",", ""))
                before = before[:-1]
            amount = nums[0] if len(nums) >= 1 else ""
            # 数量/单价按表头实际列分配（缺单价列时数量在 nums[1]）（2026-11-25）
            # 全电客运票等版式「单价」列在「数量」左侧，分配需翻转（2026-11-25 用户反馈数量/单价颠倒）
            price_before_qty = bool(header_cols and "单价" in header_cols and "数量" in header_cols
                                    and header_cols.find("单价") < header_cols.find("数量"))
            if price_before_qty:
                price = nums[2] if (len(nums) >= 3 and has_price) else ""
                qty = nums[1] if (len(nums) >= 2 and has_qty) else ""
            else:
                price = nums[1] if (len(nums) >= 2 and has_price) else ""
                if has_qty and not has_price:
                    qty = nums[1] if len(nums) >= 2 else ""
                else:
                    qty = nums[2] if (len(nums) >= 3 and has_qty) else ""
            # 明细只有金额一个数字且数量为空/1 时，单价=金额（数量1时单价与金额相等；插件单价必填）
            if has_price and not price and amount and (not qty or qty == "1"):
                price = amount
            # pdftotext 有时把“数量 单价”挤成一个 token（“1 1381.188…”），补拆（2026-11-25）
            if before and (not qty or not price):
                _m2 = re.fullmatch(r"(\d+)\s+(\d+(?:\.\d+)?)", str(before[-1]).strip())
                if _m2:
                    if not qty:
                        qty = _m2.group(1)
                    if not price:
                        price = _m2.group(2)
                    before = before[:-1]
            name = before[0] if before else ""
            # 财政票据行首是“项目编码”（如 1030159），实际名称在其后（2026-11-25）
            if name and re.fullmatch(r"\d{4,}", name) and len(before) > 1:
                before = before[1:]
                name = before[0]
            # 财政票据名称后可能粘连后续字段文本，按关键词截断（2026-11-25）
            if name:
                name = re.split(r"金额合计|车牌号|车型|入口站|出口站|其他信息|备注", name)[0].strip()
            spec = before[1] if (len(before) > 1 and has_spec) else ""
            unit = before[2] if (len(before) > 2 and has_unit) else ""
            # 财政票据无“规格型号”列时，单位紧跟在名称后（2026-11-25）
            if not unit and has_unit and not has_spec and len(before) > 1:
                unit = before[1]
            # 票面“单位”列旁的小字「计量/计量单位」常被 OCR 当成数据列，
            # 此时真正的单位落在规格型号位，需要纠正（2026-11-25）
            if unit in ("计量", "计量单位", "单位"):
                unit = spec if re.fullmatch(r"[\u4e00-\u9fa5A-Za-z]{1,4}", spec or "") else ""
                spec = ""
            elif spec in _UNIT_TOKENS and (not unit or re.fullmatch(r"[\d.,\s]+", unit or "")):
                # 规格型号列本身为空：真单位在规格位，单位位是数字（数量/单价错位）
                if not qty and unit:
                    qty = unit.strip()
                unit = spec
                spec = ""
            elif spec in _UNIT_TOKENS and unit in _UNIT_TOKENS:
                # 规格型号位与单位位都是单位词：通常是规格列空缺，保留单位、清空规格（2026-11-25）
                spec = ""
            elif spec in ("计量", "计量单位"):
                spec = ""
            # 小数形式的税率统一成百分比（0.06 → 6%），与票面显示一致（2026-11-25）
            if rate and re.fullmatch(r"0\.\d{1,4}", rate):
                try:
                    rate = "%g%%" % (float(rate) * 100)
                except ValueError:
                    pass
            if name and (amount or rate):
                import os as _os
                if _os.getenv("OCR_DBG"):
                    print("DBGROW", repr(stripped[:70]), "| tokens:", tokens, "| hdr:", header_cols, "| name:", name,
                          "| qty:", qty, "| price:", price, "| amt:", amount, "| rate:", rate, "| tax:", tax_amount, flush=True)
                # “1 4900.99”这类数量+单价被单空格连在一起时拆开（2026-11-25）
                if qty and not price:
                    _m = re.fullmatch(r"(\d+)\s+(\d+(?:\.\d+)?)", str(qty).strip())
                    if _m:
                        qty, price = _m.group(1), _m.group(2)
                items.append({
                    "name": name,
                    "specification": spec,
                    "unit": unit,
                    "quantity": qty,
                    "price": price,
                    "total": amount,
                    "tax_rate": rate,
                    "tax": tax_amount,
                })
                if not tax_rate and rate:
                    tax_rate = rate
            elif items and name and not amount and not rate and not tax_amount:
                items[-1]["name"] += name

    pretax = tax = total = ""
    match = re.search(r"合\s*计.*?¥\s*([0-9,]+\.\d{2}).*?¥\s*([0-9,]+\.\d{2})", text)
    if match:
        pretax = _money(match.group(1))
        tax = _money(match.group(2))
    if not pretax and items:
        try:
            pretax = "%.2f" % sum(float(item["total"]) for item in items)
        except Exception:
            pretax = ""
    match = re.search(r"（小写）\s*¥?\s*([0-9,]+\.\d{2})", text)
    if match:
        total = _money(match.group(1))
    # pdftotext -layout 可能把“¥969.00”断成两行（如 ¥969. / 换行 00）：去空白后再匹配（2026-11-24）
    if not total:
        flat = re.sub(r"\s+", "", text)
        m2 = re.search(r"（小写）[¥￥]?([0-9,]+\.[0-9]{2})", flat)
        if m2:
            total = _money(m2.group(1))
    # 通行费票据行程单版式：无价税合计，只有“累计金额(元) xx.xx”（2026-11-24）
    if not total:
        m3 = re.search(r"累计金额\s*[（(]?元[)）]?\s*([0-9,]+\.\d{2})", text)
        if m3:
            total = _money(m3.group(1))
    # 通行费电子行程单 / 运单明细等版式（2026-11-24）
    if not total:
        m4 = re.search(r"(?:发票金额|开票总金额|发票总金额)[^0-9]{0,20}([0-9][0-9,]*\.?[0-9]{0,2})", flat)
        if m4:
            total = _money(m4.group(1))
    if not total:
        m5 = re.search(r"交易金额\s*[:：]?\s*[¥￥]?\s*([0-9][0-9,]*\.?[0-9]{0,2})", text)
        if m5:
            total = _money(m5.group(1))
    # 算术兜底：价税合计 = 不含税金额 + 税额（两个都有而小写缺失时最可靠）
    if not total and pretax and tax:
        try:
            total = "%.2f" % (float(pretax) + float(tax))
        except ValueError:
            pass

    buyer_addr_tel = buyer_bank = ""
    seller_addr_tel = seller_bank = ""
    issuer = receiptor = reviewer = machine_code = ""
    remark_parts = []
    remark_block = []
    in_remark = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if "价税合计" in stripped:
            in_remark = True
            continue
        if in_remark and "开票人" in stripped:
            in_remark = False
        if in_remark:
            cleaned = re.sub(r"^[备注]\s*", "", stripped)
            if cleaned and cleaned not in ("备", "注", "备注"):
                # 明细行误入备注区时跳过（*项目名*… 或含 2 个以上金额）（2026-11-25）
                # 全电客运票的「出行人」行也跳过：姓名+掩码身份证+日期+地点（2026-11-25）
                if re.match(r"^\*", cleaned) or len(re.findall(r"\d+\.\d{2}", cleaned)) >= 2 \
                        or _itinerary_like(cleaned):
                    continue
                remark_block.append(cleaned)
        if "购买方地址" in stripped:
            addr = re.search(r"购买方地址[:：]\s*(.*?);", stripped)
            tel = re.search(r"电话[:：]\s*([^;]+)", stripped)
            buyer_addr_tel = " ".join(x for x in [
                addr.group(1).strip() if addr else "",
                tel.group(1).strip() if tel else "",
            ] if x)
        elif "购方开户银行" in stripped:
            bank = re.search(r"购方开户银行[:：]\s*(.*?);", stripped)
            account = re.search(r"银行账号[:：]\s*([^;]+)", stripped)
            buyer_bank = " ".join(x for x in [
                bank.group(1).strip() if bank else "",
                account.group(1).strip() if account else "",
            ] if x)
        elif "销售方地址" in stripped:
            addr = re.search(r"销售方地址[:：]\s*(.*?);", stripped)
            tel = re.search(r"电话[:：]\s*([^;]+)", stripped)
            seller_addr_tel = " ".join(x for x in [
                addr.group(1).strip() if addr else "",
                tel.group(1).strip() if tel else "",
            ] if x)
        elif "销方开户银行" in stripped:
            bank = re.search(r"销方开户银行[:：]\s*(.*?);", stripped)
            account = re.search(r"银行账号[:：]\s*([^;]+)", stripped)
            seller_bank = " ".join(x for x in [
                bank.group(1).strip() if bank else "",
                account.group(1).strip() if account else "",
            ] if x)
        else:
            m = re.search(r"开票人[:：]\s*(\S+)", stripped)
            if m:
                issuer = m.group(1)
            m = re.search(r"收款人[:：]\s*(\S+)", stripped)
            if m:
                receiptor = m.group(1)
            m = re.search(r"复核[:：]\s*(\S+)", stripped)
            if m:
                reviewer = m.group(1)
            m = re.search(r"机器编号[:：]\s*(\S+)", stripped)
            if m:
                machine_code = m.group(1)
            if (len(stripped) >= 2
                    and not stripped.startswith("¥")
                    and not stripped.startswith("*")
                    and len(re.findall(r"\d+\.\d{2}", stripped)) < 2
                    and not _itinerary_like(stripped)
                    and not re.fullmatch(r"(旅客|货物|客运|出租)?(运输|客运)服务费?", stripped)
                    and not any(key in stripped for key in
                                ("发票", "名称", "统一社会信用", "项目名称", "规格", "合计",
                                 "价税", "备注", "购买方", "销售方", "购方", "销方", "开票人",
                                 "开票日期", "开票时间", "下载次数"))):
                if re.search(r"[\u4e00-\u9fa5]{2,}", stripped):
                    remark_parts.append(stripped)

    remark = "\n".join(remark_block) if remark_block else (remark_parts[-1] if remark_parts else "")

    type_code = detect_type(text)
    if "全电" in text or ("电子发票（普通发票）" in text and len(number) >= 20 and not code):
        type_code = "10108"

    return {
        "type": type_code,
        "InvoiceCode": code,
        "InvoiceNumber": number,
        "InvoiceDate": date,
        "InvoiceCheckCode": check_code,
        "BuyerCompany": buyer,
        "BuyerTaxCode": buyer_tax,
        "InvoiceCompany": seller,
        "TaxpayerCode": seller_tax,
        "TotalPrice": pretax,
        "TotalTaxPrice": tax,
        "Amount": total,
        "Taxrate": tax_rate,
        "BuyContent": "、".join(item["name"] for item in items),
        "InvoicesDetail": items,
        "BuyerAddrTel": buyer_addr_tel,
        "BuyerBankAccount": buyer_bank,
        "SellerAddrTel": seller_addr_tel,
        "SellerBankAccount": seller_bank,
        "Issuer": issuer,
        "Receiptor": receiptor,
        "Reviewer": reviewer,
        "MachineCode": machine_code,
        "InvoiceComment": remark,
        "InvoiceCategoryCode": "10",
    }


def _field_score(items: List[dict]) -> int:
    """识别结果关键字段完整度（号码+金额+日期+时间），用于兜底重试决策。
    日期/时间计入：出租车点阵日期行靠增强重试救回，增强版须严格优于原版才切换（2026-11-25）。"""
    n = 0
    for it in items:
        if it.get("InvoiceNumber"):
            n += 1
        if it.get("Amount") or it.get("TotalPrice"):
            n += 1
        if it.get("InvoiceDate"):
            n += 1
        if it.get("TimeGeton") or it.get("TimeGetoff"):
            n += 1
    return n


def _needs_retry(items: List[dict], type_code: str) -> bool:
    """兜底重试触发条件：号码+金额全空；或出租车缺日期（点阵日期行淡墨，增强可救）（2026-11-25）。"""
    if _field_score(items) == 0:
        return True
    if type_code == "10500":
        for it in items:
            if not it.get("InvoiceDate"):
                return True
    return False


def _fix_dm_num(s: str, limit: int):
    """点阵数字纠偏：允许 0↔8 混淆与长度膨胀（月 889→9、日 298→29），返回首个 ≤limit 的合理值。
    3 位数且以 8 结尾时先剥离尾部 8（「日」字形被并进数字）。"""
    s = (s or "").strip()
    if not s.isdigit():
        return None
    try:
        if len(s) == 3 and s.endswith("8") and 1 <= int(s[:-1]) <= limit:
            return int(s[:-1])
        if 1 <= int(s) <= limit:
            return int(s)
        if len(s) >= 2 and 1 <= int(s[-2:]) <= limit:
            return int(s[-2:])
        for i, ch in enumerate(s):
            if ch == "8":
                v = s[:i] + "0" + s[i + 1:]
                if 1 <= int(v) <= limit:
                    return int(v)
                if len(v) >= 2 and 1 <= int(v[-2:]) <= limit:
                    return int(v[-2:])
    except ValueError:
        return None
    return None


def _retry_taxi_date(path: str, tmpdir: str, lines: List[Line]) -> str:
    """出租车点阵日期行专项兜底（2026-11-25 陕西票）：日期墨迹极淡，整图 OCR/灰度增强都读不出。
    以 Date/日期 标签行坐标为锚，**横向多档裁带 + 放大**分别重 OCR，取第一个能解析出日期的。
    裁剪要点：只取标签附近横向区域（全宽条会裁进侧边竖排印字把 OCR 带偏）；
    宽度要足够覆盖「2026年09月29日」（短了会截成 20269月2）。"""
    if not lines:
        return ""
    anchor = None
    for l in lines:
        lt = _norm(l.text)
        if re.search(r"日期|Date", lt, re.I) and len(lt) <= 16:
            anchor = l
            break
    if anchor is None:
        for l in lines:
            if re.search(r"日期|Date", l.text, re.I):
                anchor = l
                break
    if anchor is None:
        return ""
    try:
        import numpy as np
        from PIL import Image
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        arr = np.array(img)[:, :, 0]
        # (左边界基准, 宽度, 上下留白, 放大倍数)
        variants = [
            (anchor.x1 - 20, anchor.x2 - anchor.x1 + 520, 45, 3),
            (anchor.x2 + 0, 520, 45, 4),
            (anchor.x2 + 10, 700, 50, 3),
            (anchor.x1 - 20, anchor.x2 - anchor.x1 + 420, 40, 3),
        ]
        for i, (left, width, pad, scale) in enumerate(variants):
            x0 = max(0, int(left))
            x1 = min(w0, int(left + width))
            y0 = max(0, int(anchor.yc - pad))
            y1 = min(h0, int(anchor.yc + pad))
            if x1 - x0 < 60 or y1 - y0 < 20:
                continue
            band = Image.fromarray(arr[y0:y1, x0:x1])
            band = band.resize((band.width * scale, band.height * scale), Image.LANCZOS)
            bp = os.path.join(tmpdir, "dateband%d.png" % i)
            band.save(bp)
            bt = "\n".join(l.text for l in ocr_lines(bp, "3"))
            if not bt:
                continue
            got = _extract_taxi(bt, []).get("InvoiceDate")
            if got:
                log.info("taxi date band v%d -> %s", i + 1, got)
                return got
        return ""
    except Exception:
        log.exception("taxi date band ocr failed")
        return ""


def _split_page_invoices(page_text: str) -> list:
    """一页两联/多联打印：按「电子发票」标题出现位置把页面切成多张发票的文本块（2026-11-25 发票.pdf）。
    无标题或只有一个标题时返回整页。"""
    marks = [m.start() for m in re.finditer(r"电子发票", page_text)]
    if len(marks) < 2:
        return [page_text]
    segs = []
    for i, s in enumerate(marks):
        e = marks[i + 1] if i + 1 < len(marks) else len(page_text)
        segs.append(page_text[s:e])
    return segs


def _pdf_multi_invoice(image_bytes: bytes) -> list:
    """多页 PDF 且每页都是独立发票时逐页解析（合集 PDF，2026-11-25 油补发票/行程发票）。
    逐页跑 detect_type + 提取（可跨票种：铁路电子客票+全电票混排），
    ≥2 页产出**不同**号码才返回，否则 []（跨页大票/封面页走原整文逻辑）。
    注意不能按「含发票号码标签」预筛——12306 数电铁路票字体缺失时标签渲染成 □□。"""
    if not _is_pdf(image_bytes):
        return []
    try:
        import pymupdf
        doc = pymupdf.open(stream=image_bytes, filetype="pdf")
        pages = [_fix_radicals(pg.get_text("text", sort=True)) for pg in doc]
        doc.close()
    except Exception:
        return []
    if len(pages) < 2:
        return []
    items, numbers = [], set()
    for p in pages:
        if not p.strip():
            continue
        for seg in _split_page_invoices(p):
            try:
                ptype = detect_type(seg)
                if ptype in ("10100", "10101", "10102", "10103", "10107", "10108", "10400", "10507", "20105"):
                    res = [it for it in [_extract_pdf_invoice(seg)] if it]
                else:
                    res = _dispatch_extract(seg, [], ptype)
            except Exception:
                res = []
            for r in res or []:
                num = r.get("InvoiceNumber") or r.get("number") or ""
                if num and num not in numbers:
                    numbers.add(num)
                    items.append(r)
    return items if len(items) >= 2 else []


def _dispatch_extract(text: str, lines: List[Line], type_code: str,
                      path: str = "", tmpdir: str = "") -> List[dict]:
    if type_code in ("10100", "10101", "10102", "10103", "10107", "10108", "10400"):
        return [_extract_vat(text, lines, type_code, path, tmpdir)]
    if type_code == "10104":
        return [_extract_vehicle(text, lines)]
    if type_code == "10105":
        return [_extract_used_vehicle(text, lines)]
    if type_code == "10200":
        return _extract_quota(text, lines)
    if type_code == "10500":
        return [_extract_taxi(text, lines)]
    if type_code == "10503":
        return [_extract_train(text, lines)]
    if type_code in ("10505", "10505a"):
        return _extract_bus_items(text, lines)
    if type_code == "10506":
        return [_extract_plane(text, lines)]
    if type_code == "10507":
        return [_extract_toll(text, lines)]
    if type_code == "20105":
        return [_extract_itinerary(text, lines)]
    item = _extract_vat(text, lines, type_code)
    if "InvoiceNumber" not in item and "InvoiceCode" not in item:
        item = _extract_bus(text, lines)
        item["type"] = type_code
    return [item]


def _split_by_gutters(img, min_gap_ratio: float = 0.008, ink_ratio: float = 0.002) -> list:
    """按页面图像的空白投影切分拼版（2x2 / 1x2 等）：返回 [(box, (row, col))]。
    官方电子票拼版背景为白，票与票之间有贯穿空白；投影到行/列后空白带即分隔线。
    无法切出 ≥2 块时返回 []。"""
    try:
        import numpy as np
        g = np.array(img.convert("L"), dtype=np.uint8)
        H, W = g.shape
        dark = g < 160
        col_ink = dark.sum(axis=0) / max(H, 1)
        row_ink = dark.sum(axis=1) / max(W, 1)
        min_gap = max(8, int(W * min_gap_ratio))

        def _bands(ink, min_gap_len):
            """返回空白带 [(start, end)]，长度小于 min_gap_len 的忽略。"""
            out, start = [], None
            for i, v in enumerate(ink):
                if v <= ink_ratio:
                    if start is None:
                        start = i
                else:
                    if start is not None and i - start >= min_gap_len:
                        out.append((start, i))
                    start = None
            if start is not None and len(ink) - start >= min_gap_len:
                out.append((start, len(ink)))
            return out

        col_gaps = _bands(col_ink, min_gap)
        row_gaps = _bands(row_ink, max(8, int(H * min_gap_ratio)))

        def _cuts(gaps, total):
            # 只保留不与边缘相连的空白带中心作为切线
            return [int((s + e) / 2) for s, e in gaps if s > total * 0.05 and e < total * 0.95]

        xcuts = _cuts(col_gaps, W)
        ycuts = _cuts(row_gaps, H)
        xs = [0] + xcuts + [W]
        ys = [0] + ycuts + [H]
        tiles = []
        for i in range(len(ys) - 1):
            for j in range(len(xs) - 1):
                box = (xs[j], ys[i], xs[j + 1], ys[i + 1])
                if box[2] - box[0] < W * 0.15 or box[3] - box[1] < H * 0.10:
                    continue
                sub = dark[box[1]:box[3], box[0]:box[2]]
                if sub.size == 0 or sub.mean() < 0.004:
                    continue
                tiles.append((box, (i, j)))
        return tiles if len(tiles) >= 2 else []
    except Exception:
        log.exception("split by gutters failed")
        return []


def _split_by_anchors_gutters(img, lines) -> list:
    """按「发票号码锚点」约束 + 「空白投影」选刀的位置切分拼版。返回 [(box, (row, col))]。

    为什么不能只用空白投影：票面内部常有横向留白（明细区与合计区之间），
    会在一张票中间多切一刀，把「合计/价税合计」切到下一块里（2026-11-26 票据3张480）。
    为什么不能只用锚点中点：号码印在票的上部，中点常落在票内部同样切坏。
    组合做法：相邻两行（列）锚点之间必有且只有一个切点，在该区间内挑**最宽的空白带**下刀。
    """
    try:
        import numpy as np
        if not lines:
            return []
        anchors = []
        for l in lines:
            m = re.search(r"(?:发票号码|发票代码|票据号码|票据代码)[:：]?\s*([0-9]{8,20})",
                          _norm(l.text))
            if m:
                anchors.append((l.xc, l.yc))
        if len(anchors) < 2:
            return []
        g = np.array(img.convert("L"), dtype=np.uint8)
        H, W = g.shape
        dark = g < 160
        col_ink = dark.sum(axis=0) / max(H, 1)
        row_ink = dark.sum(axis=1) / max(W, 1)
        ink_th = 0.002

        def _clusters(vals, gap):
            vals = sorted(vals)
            out, cur = [], [vals[0]]
            for v in vals[1:]:
                if v - cur[-1] > gap:
                    out.append(sum(cur) / len(cur))
                    cur = [v]
                else:
                    cur.append(v)
            out.append(sum(cur) / len(cur))
            return out

        def _widest_gap(ink, lo, hi):
            """在 (lo, hi) 区间内找最宽的低墨迹带，返回其中心；没有则返回 None。"""
            lo, hi = max(0, int(lo)), min(len(ink), int(hi))
            best, start = None, None
            for i in range(lo, hi):
                if ink[i] <= ink_th:
                    if start is None:
                        start = i
                else:
                    if start is not None:
                        if best is None or i - start > best[1] - best[0]:
                            best = (start, i)
                        start = None
            if start is not None and (best is None or hi - start > best[1] - best[0]):
                best = (start, hi)
            if best and best[1] - best[0] >= 6:
                return int((best[0] + best[1]) / 2)
            return None

        rows = _clusters([a[1] for a in anchors], H * 0.15)
        cols = _clusters([a[0] for a in anchors], W * 0.25)

        ycuts = []
        for y1, y2 in zip(rows, rows[1:]):
            c = _widest_gap(row_ink, y1, y2)
            ycuts.append(c if c is not None else int((y1 + y2) / 2))
        xcuts = []
        for x1, x2 in zip(cols, cols[1:]):
            c = _widest_gap(col_ink, x1, x2)
            xcuts.append(c if c is not None else int((x1 + x2) / 2))

        # 末行/末列若下方仍有票，切点取最后一个锚点之后的最宽空白带（避免把票尾切掉）
        ys = [0] + sorted(ycuts) + [H]
        xs = [0] + sorted(xcuts) + [W]
        tiles = []
        for i in range(len(ys) - 1):
            for j in range(len(xs) - 1):
                box = (xs[j], ys[i], xs[j + 1], ys[i + 1])
                if box[2] - box[0] < W * 0.15 or box[3] - box[1] < H * 0.08:
                    continue
                sub = dark[box[1]:box[3], box[0]:box[2]]
                if sub.size == 0 or sub.mean() < 0.004:
                    continue
                # 只保留「含锚点」的块：锚点不在块内的说明是切碎的残块
                if not any(box[0] <= ax <= box[2] and box[1] <= ay <= box[3]
                           for ax, ay in anchors):
                    continue
                tiles.append((box, (i, j)))
        return tiles if len(tiles) >= 2 else []
    except Exception:
        log.exception("split by anchors+gutters failed")
        return []


def _split_page_tiles(path: str, lines: List[Line], tmpdir: str) -> list:
    """一页多张票（2x2 / 1x2 拼版、扫描件）：**优先按空白投影切块**，其次按发票号码锚点中点切。
    返回 [(png_path, tag)]；切不出 ≥2 块时返回 []（整页照旧处理）。2026-11-25"""
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        tiles = []
        # ① 锚点约束 + 空白选刀（最稳，2026-11-26）
        boxes = _split_by_anchors_gutters(img, lines)
        # ② 锚点不足时退回纯空白投影
        if not boxes:
            boxes = _split_by_gutters(img)
        for box, tag in boxes:
            tp = os.path.join(tmpdir, "tile_%d_%d.png" % tag)
            img.crop(box).save(tp)
            tiles.append((tp, "%d-%d" % (tag[0] + 1, tag[1] + 1)))
        if tiles:
            return tiles
    except Exception:
        log.exception("tile split failed, fall back to anchors")
    if not lines:
        return []
    anchors = []
    for l in lines:
        m = re.search(r"(?:发票号码|发票代码|票据号码|票据代码)[:：]?\s*([0-9]{8,20})", _norm(l.text))
        if m:
            anchors.append((l.xc, l.yc, m.group(1)))
    # 去重：同位置重复识别
    uniq = []
    for x, y, n in sorted(anchors, key=lambda a: (a[1], a[0])):
        if any(abs(x - u[0]) < 40 and abs(y - u[1]) < 40 for u in uniq):
            continue
        uniq.append((x, y, n))
    if len(uniq) < 2:
        return []
    try:
        import numpy as np
        from PIL import Image
        img = Image.open(path).convert("RGB")
        W, H = img.size

        def _clusters(vals, gap):
            vals = sorted(vals)
            out, cur = [], [vals[0]]
            for v in vals[1:]:
                if v - cur[-1] > gap:
                    out.append(cur)
                    cur = [v]
                else:
                    cur.append(v)
            out.append(cur)
            return [sum(c) / len(c) for c in out]

        rows = _clusters([u[1] for u in uniq], H * 0.15)
        cols = _clusters([u[0] for u in uniq], W * 0.25)

        def _bounds(centers, total):
            edges = [0]
            for i in range(len(centers) - 1):
                edges.append(int((centers[i] + centers[i + 1]) / 2))
            edges.append(total)
            return edges

        yb, xb = _bounds(rows, H), _bounds(cols, W)
        tiles = []
        for i, y in enumerate(rows):
            for j, x in enumerate(cols):
                box = (xb[j], yb[i], xb[j + 1], yb[i + 1])
                if box[2] - box[0] < 80 or box[3] - box[1] < 80:
                    continue
                tp = os.path.join(tmpdir, "tile_%d_%d.png" % (i, j))
                img.crop(box).save(tp)
                tiles.append((tp, "%d-%d" % (i + 1, j + 1)))
        return tiles
    except Exception:
        log.exception("split page tiles failed")
        return []


@contextmanager
def _heavy_scan_slot(slots: int = 3, wait_s: float = 180.0):
    """跨 worker 的重扫描并发闸（临时文件占位）。
    多页扫描件单请求峰值约 1.8G，若 8 个 worker 同时处理会撞到总内存（2026-11-25 实测 4 并发峰值 29.5G 被 OOM）。
    拿不到槽位就排队，超时也放行（不阻塞用户）。"""
    slotdir = os.path.join(tempfile.gettempdir(), "zmciv-scan-slots")
    try:
        os.makedirs(slotdir, exist_ok=True)
    except Exception:
        yield
        return
    mine = None
    deadline = time.time() + wait_s
    while True:
        for i in range(slots):
            path = os.path.join(slotdir, "s%d" % i)
            try:
                # 清理陈旧占位（进程被杀时没来得及删）
                if os.path.exists(path) and time.time() - os.path.getmtime(path) > 900:
                    os.unlink(path)
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                mine = path
                break
            except FileExistsError:
                continue
            except Exception:
                mine = None
                break
        if mine or time.time() > deadline:
            break
        time.sleep(0.5)
    try:
        yield
    finally:
        if mine:
            try:
                os.unlink(mine)
            except Exception:
                pass


def _iter_scan_pdf_pages(image_bytes: bytes, max_pages: int = 20):
    """无文本层 PDF（扫描件/照片拼版）逐页渲染，**流式** yield (png_bytes, page_no)。
    单页返回空（让原单页流程照旧处理）。
    ⚠️必须流式 + 低 dpi + 逐页 gc：一次性把多页 PNG 存列表、或高 dpi 连续 OCR，都会让 worker
    内存峰值冲到数 GB 被 OOM kill（2026-11-25 实测 4 worker 峰值 29.5G）。"""
    if not _is_pdf(image_bytes):
        return
    doc = None
    try:
        import pymupdf
        doc = pymupdf.open(stream=image_bytes, filetype="pdf")
        if doc.page_count < 2:
            return
        pages = min(doc.page_count, max_pages)
        # 页数越多、单页 dpi 越低（20 页以上用 150dpi），避免内存池被连续大图撑爆
        dpi = 200 if pages <= 6 else (170 if pages <= 12 else 150)
        for idx in range(pages):
            try:
                pg = doc[idx]
                if not pg.get_text("text").strip() and len(pg.get_images()) == 0 \
                        and len(pg.get_drawings() or []) < 20:
                    continue
                pix = pg.get_pixmap(dpi=dpi)
                data = pix.tobytes("png")
                del pix
                yield data, idx + 1
                del data
                if idx % 3 == 2:
                    import gc
                    gc.collect()
            except Exception:
                log.exception("scan pdf page %d render failed", idx + 1)
                continue
    except Exception:
        log.exception("scan pdf open failed")
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _extract_xml_einvoice(data: bytes) -> Optional[dict]:
    """数电票 XML（<EInvoice>）结构化直读（2026-11-26）。

    数电票 XML 由开票平台导出，字段全部结构化（EIid/购销方/金额/明细/日期），
    直接解析即可拿到 100% 准确字段；此前 XML 被当图片送 OCR 导致 500（「调用接口失败」）。
    """
    head = data[:64].lstrip()
    if not head.startswith(b"<"):
        return None
    try:
        import xml.etree.ElementTree as ET

        root = ET.fromstring(data)
    except Exception:
        return None
    if root is None or root.tag != "EInvoice":
        return None

    def txt(path):
        el = root.find(path)
        return (el.text or "").strip() if el is not None and el.text else ""

    header = root.find("Header")

    def htxt(tag):
        if header is None:
            return ""
        el = header.find(".//" + tag)
        return (el.text or "").strip() if el is not None and el.text else ""

    number = txt("TaxSupervisionInfo/InvoiceNumber") or htxt("EIid")
    if not number:
        return None
    # 票种：GeneralOrSpecialVAT 01/专用 → 10107 全电专票，其余 → 10108 全电普票
    gst = htxt("GeneralOrSpecialVAT/LabelName") or htxt("GeneralOrSpecialVAT/LabelCode")
    type_code = "10107" if ("专用" in gst or gst == "01") else "10108"

    seller = root.find("EInvoiceData/SellerInformation")
    buyer = root.find("EInvoiceData/BuyerInformation")

    def node_text(node, tag):
        if node is None:
            return ""
        el = node.find(tag)
        return (el.text or "").strip() if el is not None and el.text else ""

    def addr_tel(node, addr_tag, tel_tag):
        return " ".join(x for x in [node_text(node, addr_tag), node_text(node, tel_tag)] if x)

    def bank_acc(node, bank_tag, acc_tag):
        return " ".join(x for x in [node_text(node, bank_tag), node_text(node, acc_tag)] if x)

    items = []
    for el in root.findall("EInvoiceData/IssuItemInformation"):
        def itxt(tag, _el=el):
            e = _el.find(tag)
            return (e.text or "").strip() if e is not None and e.text else ""

        name = itxt("ItemName")
        if not name:
            continue
        items.append({
            "name": name,
            "specification": itxt("SpecMod"),
            "unit": itxt("MeaUnits"),
            "quantity": itxt("Quantity"),
            "price": itxt("UnPrice"),
            "total": itxt("Amount"),
            "tax_rate": itxt("TaxRate"),
            "tax": itxt("ComTaxAm"),
        })

    total = txt("EInvoiceData/BasicInformation/TotalTax-includedAmount")
    pretax = txt("EInvoiceData/BasicInformation/TotalAmWithoutTax")
    tax = txt("EInvoiceData/BasicInformation/TotalTaxAm")
    date = txt("TaxSupervisionInfo/IssueTime")
    remark = txt("EInvoiceData/AdditionalInformation/Remark")
    buyer_name = node_text(buyer, "BuyerName")
    seller_name = node_text(seller, "SellerName")
    tax_rate = items[0]["tax_rate"] if len(items) == 1 else ""

    # 供审计/证据比对用的伪文本
    audit_text = "\n".join(x for x in [
        "发票号码：" + number,
        "开票日期：" + date if date else "",
        "购买方名称：" + buyer_name if buyer_name else "",
        "销售方名称：" + seller_name if seller_name else "",
        "价税合计：" + total if total else "",
        remark,
    ] if x)

    return {
        "type": type_code,
        "InvoiceCode": "",
        "InvoiceNumber": number,
        "InvoiceDate": date,
        "InvoiceCheckCode": "",
        "BuyerCompany": buyer_name,
        "BuyerTaxCode": node_text(buyer, "BuyerIdNum"),
        "InvoiceCompany": seller_name,
        "TaxpayerCode": node_text(seller, "SellerIdNum"),
        "TotalPrice": pretax,
        "TotalTaxPrice": tax,
        "Amount": total,
        "Taxrate": tax_rate,
        "BuyContent": "、".join(it["name"] for it in items),
        "InvoicesDetail": items,
        "BuyerAddrTel": addr_tel(buyer, "BuyerAddr", "BuyerTelNum"),
        "BuyerBankAccount": bank_acc(buyer, "BuyerBankName", "BuyerBankAccNum"),
        "SellerAddrTel": addr_tel(seller, "SellerAddr", "SellerTelNum"),
        "SellerBankAccount": bank_acc(seller, "SellerBankName", "SellerBankAccNum"),
        "Issuer": txt("EInvoiceData/BasicInformation/Drawer"),
        "Receiptor": "",
        "Reviewer": "",
        "MachineCode": "",
        "InvoiceComment": remark,
        "InvoiceCategoryCode": "10",
        "_audit_text": audit_text,
    }


def _ofd_text_blocks(data: bytes) -> Optional[list]:
    """解压 OFD（zip 容器），按文档顺序收集全部 TextCode 文本块。非 OFD 返回 None。"""
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        import io as _io
        import zipfile as _zipfile
        import xml.etree.ElementTree as ET

        zf = _zipfile.ZipFile(_io.BytesIO(data))
        names = zf.namelist()
        if "OFD.xml" not in names:
            return None
        pages = sorted(n for n in names if n.endswith("Content.xml"))
        blocks = []
        for n in pages:
            try:
                xml_text = zf.read(n).decode("utf-8", "replace")
            except Exception:
                continue
            for m in re.finditer(r"<(?:\w+:)?TextCode[^>]*>(.*?)</(?:\w+:)?TextCode>", xml_text, re.S):
                t = m.group(1).strip()
                m2 = re.fullmatch(r"<!\[CDATA\[(.*?)\]\]>", t, re.S)
                if m2:
                    t = m2.group(1).strip()
                if t:
                    blocks.append(t)
        return blocks
    except Exception:
        return None


def _is_ofd_label(t: str) -> bool:
    """OFD 两段式版式里的“标签块”：冒号结尾/含括号标签/单字竖排标签/表头关键词。"""
    if not t:
        return False
    if "：" in t or ":" in t or "（" in t or "(" in t:
        return True
    if len(t) <= 2 and re.fullmatch(r"[\u4e00-\u9fa5]", t):
        return True
    # 标题被拆成多块（「电子发票（」「普通」「发票）」）：短纯中文且含票种词的都算标签侧
    if len(t) <= 10 and re.fullmatch(r"[\u4e00-\u9fa5（）()]+", t) and re.search(r"发票|普通|专用|电子|全电|增值税|卷", t):
        return True
    if re.fullmatch(r"[购销买]卖?方信?息?", t) or t in ("合计", "项目名称", "备注", "开票人"):
        return True
    return bool(re.search(r"号码|日期|代码|名称|识别号|信用代码|金额|税率|税额|合计|车牌|通行日期|单价|数量|单位|规格|项目|地址|电话|开户行|账号|收款|复核|开票人|备注", t))


def _extract_ofd_invoice(data: bytes) -> Optional[dict]:
    """税控/数电 OFD 直读（2026-11-26）：解压取文本 → 先试现有文本层规则 → 再用值组模式解析。

    此前 OFD 被当图片送 OCR 直接 500；本分支只对含 OFD.xml 的 zip 生效，失败返回 None
    （行为与今天一致，不会更糟）。
    """
    blocks = _ofd_text_blocks(data)
    if not blocks:
        return None
    joined = "\n".join(blocks)
    # 非增值税 OFD（行程单/铁路/出租车等）没有渲染器、字段模板完全不同 → 不硬造字段，保持与今天一致
    base_type = detect_type(joined) or ""
    if base_type and base_type not in ("10100", "10101", "10102", "10103", "10107", "10108",
                                       "10400", "10200", "10203"):
        return None
    # 票种：存在独立 20 位号码块 = 数电票（标题常被拆成多块，detect_type 的连续子串判据会失效）
    if any(re.fullmatch(r"\d{20}", t) for t in blocks):
        type_code = "10107" if "专用发票" in joined else "10108"
    else:
        type_code = base_type or ("10108" if "电子发票" in joined or "全电" in joined else "")

    # 值窗：找到第一个「连续 ≥5 个标签块」的位置——
    # 标签组几乎从 0 开始（≤3）= 标签在前版式，值组在整段标签组之后；否则值组在标签组之前
    values = []
    run = 0
    for i, t in enumerate(blocks):
        run = run + 1 if _is_ofd_label(t) else 0
        if run >= 5:
            group_start = i - run + 1  # 标签组起点
            j = i + 1
            while j < len(blocks) and _is_ofd_label(blocks[j]):
                j += 1  # 标签组可能比首个 5 连更长，延伸到整组结束
            values = blocks[:group_start] if group_start > 3 else blocks[j:]
            break
    if not values:
        values = blocks

    def first(pat, seq):
        for t in seq:
            m = re.fullmatch(pat, t.strip())
            if m:
                return m.group(0) if m.groups() == tuple() else m.group(1)
        return ""

    if values:
        # 号码：优先 20 位数电票号（税号/代码可能更长，不能只限 8-20 位）；老式票回退 8 位（排除 20260921 日期形）
        number = first(r"\d{20}", values) or first(r"(?!20\d{6})\d{8}", values) or ""
        if not number:
            return None
        date = first(r"\d{4}年\d{1,2}月\d{1,2}日", values)
        date = re.sub(r"年|月", "-", date).replace("日", "") if date else ""
        # 购销方/税号：值前版式在号码之前、标签前版式在号码之后，两段都扫；组织名按后缀词识别
        taxcodes = [t for t in values if re.fullmatch(r"[0-9A-Z]{15,20}", t) and t != number
                    and not re.fullmatch(r"20\d{6}", t)]
        _org_suffix = re.compile(r"(?:公司|有限|厂|店|馆|中心|集团|市场|工作室|合伙|经营部|服务部|经销部)$")
        companies = [t for t in values if len(t) >= 6 and _org_suffix.search(t)
                     and "：" not in t and ":" not in t
                     and not t.startswith("*")
                     and not re.fullmatch(r"[0-9A-Z]{15,20}", t)
                     and not re.search(r"入口|出口|收费站|通行日期|地址|银行", t)
                     and not re.fullmatch(r"[壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整零]+", t)]
        buyer = seller = buyer_tax = seller_tax = ""
        ours = (os.getenv("OCR_OUR_COMPANY") or "").strip()  # 生产部署请设置 OCR_OUR_COMPANY=贵司单位名
        if len(companies) >= 2:
            if ours and any(ours in c for c in companies):
                buyer = next(c for c in companies if ours in c)
                seller = next(c for c in companies if c != buyer)
            else:
                buyer, seller = companies[0], companies[1]
        elif len(companies) == 1:
            buyer = companies[0]
        if len(taxcodes) >= 2:
            buyer_tax, seller_tax = taxcodes[0], taxcodes[1]

        # 明细：从第一个 *xx* 名称块起（遇到标签块即截断），按「小数=金额、%为税率、单位词表=单位、其余短中文=规格」分派
        items = []
        item_names = [t for t in values if t.startswith("*")]
        if item_names:
            start = values.index(item_names[0])
            row = {"name": item_names[0], "specification": "", "unit": "", "quantity": "1",
                   "price": "", "total": "", "tax_rate": "", "tax": ""}
            seg = values[start + 1: start + 16]
            _cut = next((i for i, t in enumerate(seg) if _is_ofd_label(t)), len(seg))
            seg = seg[:_cut]
            rates = [t for t in seg if re.fullmatch(r"(?:\d{1,3}(?:\.\d+)?)%|不征税|免税|零税率|\*", t)]
            rate_pos = -1
            if rates:
                row["tax_rate"] = rates[0]
                rate_pos = seg.index(rates[0])
            decs = [t for t in seg if re.fullmatch(r"\d{1,10}\.\d{1,6}", t)]
            if decs:
                # 金额=最大小数（单价≤金额）；单价=首个小数（通行费票无单价列时两者相同）
                try:
                    total_v = max(float(d.replace(",", "")) for d in decs)
                except ValueError:
                    total_v = 0.0
                row["total"] = ("%0.2f" % total_v) if total_v else decs[-1]
                row["price"] = decs[0] if decs[0] != row["total"] else (decs[1] if len(decs) > 1 and decs[1] != row["total"] else row["total"])
                # 税额 = 与 金额×税率 最接近的小数（±0.06），否则取税率后的第一个小数
                row["tax"] = ""
                if row["tax_rate"].endswith("%"):
                    try:
                        expect = total_v * float(row["tax_rate"][:-1]) / 100.0
                        cand = [d for d in decs if abs(float(d.replace(",", "")) - expect) <= 0.06]
                        if cand:
                            row["tax"] = cand[0]
                    except ValueError:
                        pass
                if not row["tax"] and rate_pos >= 0:
                    after_rate = [t for t in seg[rate_pos + 1:] if re.fullmatch(r"\d{1,10}\.\d{1,6}", t)]
                    row["tax"] = after_rate[0] if after_rate else ""
            else:
                ints = [t for t in seg if re.fullmatch(r"\d{1,6}", t) and not re.fullmatch(r"20\d{6}", t)]
                if ints:
                    row["total"] = row["price"] = ints[0]
            # 数量：第一个小数前的纯整数（排除 8 位通行日期）
            for t in seg:
                if re.fullmatch(r"\d{1,10}\.\d{1,6}", t):
                    break
                if re.fullmatch(r"\d{1,6}", t) and not re.fullmatch(r"20\d{6}", t):
                    row["quantity"] = t
                    break
            unit_parts, spec_parts = [], []
            for t in seg:
                if (re.fullmatch(r"\d+(\.\d+)?", t) or t.startswith("*")
                        or re.fullmatch(r"(?:\d{1,3}(?:\.\d+)?)%|不征税|免税|零税率", t)
                        or re.fullmatch(r"20\d{6}", t)):
                    continue
                if t in _UNIT_TOKENS:
                    unit_parts.append(t)
                elif re.search(r"[\u4e00-\u9fa5A-Z]", t):
                    spec_parts.append(t)
            if spec_parts:
                row["specification"] = " ".join(spec_parts[:2])
            if unit_parts:
                row["unit"] = unit_parts[0]
            items.append(row)

        # 票面金额：¥（可能与数值分块）+ 大写金额锚定——¥ 里与大写相等的=价税合计，其余大的=不含税、小的=税额
        amounts = []
        for i, t in enumerate(values):
            if t in ("¥", "￥") and i + 1 < len(values) and re.fullmatch(r"\d{1,10}(?:\.\d{1,2})?", values[i + 1]):
                try:
                    amounts.append(float(values[i + 1].replace(",", "")))
                except ValueError:
                    pass
            elif t.startswith(("¥", "￥")) and len(t) > 1:
                try:
                    amounts.append(float(t[1:].replace(",", "")))
                except ValueError:
                    pass
        total = pretax = tax_amt = ""
        daxie = next((t for t in values if re.fullmatch(r"[壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整零]{3,}", t)), "")
        if daxie:
            try:
                total = _cn_amount(daxie)
            except Exception:
                total = ""
        try:
            others = sorted((a for a in amounts if not total or abs(a - float(total)) > 0.005), reverse=True)
        except ValueError:
            others = []
        if not total and amounts:
            total = "%0.2f" % max(amounts)
        if not pretax and others:
            pretax = "%0.2f" % others[0]
            if not tax_amt and len(others) > 1:
                tax_amt = "%0.2f" % others[-1]
        if items and items[0]["total"] and not total:
            try:
                tax_amt = items[0]["tax"] or tax_amt
                pretax = items[0]["total"] or pretax
                total = ("%0.2f" % (float(pretax) + float(tax_amt or 0))) if tax_amt else pretax
            except (ValueError, TypeError):
                total = ""

        remark = ""
        for t in values:
            if "汇总开具" in t or "运单" in t:
                remark = t
                break
        issuer = ""
        for t in blocks:
            if t.startswith("开票人") and "：" in t:
                issuer = t.split("：", 1)[-1].strip()

        if not number:
            return None
        audit_text = "\n".join(x for x in [
            "发票号码：" + number,
            "开票日期：" + date if date else "",
            "购买方名称：" + buyer if buyer else "",
            "销售方名称：" + seller if seller else "",
            "价税合计：" + total if total else "",
            remark,
        ] if x)
        return {
            "type": type_code or "10108",
            "InvoiceCode": "",
            "InvoiceNumber": number,
            "InvoiceDate": date,
            "InvoiceCheckCode": "",
            "BuyerCompany": buyer,
            "BuyerTaxCode": buyer_tax,
            "InvoiceCompany": seller,
            "TaxpayerCode": seller_tax,
            "TotalPrice": pretax,
            "TotalTaxPrice": tax_amt,
            "Amount": total,
            "Taxrate": (items[0]["tax_rate"] if items and len(items) == 1 else ""),
            "BuyContent": "、".join(it["name"] for it in items),
            "InvoicesDetail": items,
            "BuyerAddrTel": "",
            "BuyerBankAccount": "",
            "SellerAddrTel": "",
            "SellerBankAccount": "",
            "Issuer": issuer,
            "Receiptor": "",
            "Reviewer": "",
            "MachineCode": "",
            "InvoiceComment": remark,
            "InvoiceCategoryCode": "10",
            "_audit_text": audit_text,
        }
    return None


def recognize(image_bytes: bytes, hint: str = "", quick: bool = False) -> dict:
    started = time.time()
    xml_item = _extract_xml_einvoice(image_bytes)
    if xml_item:
        log.info("e-invoice xml parsed in %.1fs, type=%s, number=%s",
                 time.time() - started, xml_item.get("type"), xml_item.get("InvoiceNumber"))
        return {"result": 1, "response": {"data": {"identify_results": [xml_item]}},
                "_text": xml_item.pop("_audit_text", "")}
    ofd_item = _extract_ofd_invoice(image_bytes)
    if ofd_item:
        log.info("ofd parsed in %.1fs, type=%s, number=%s",
                 time.time() - started, ofd_item.get("type"), ofd_item.get("InvoiceNumber"))
        return {"result": 1, "response": {"data": {"identify_results": [ofd_item]}},
                "_text": ofd_item.pop("_audit_text", "")}
    pdf_text = _pdf_text_layer(image_bytes)
    if pdf_text:
        # 多页合集 PDF：每页独立发票（可跨票种）时逐页解析，优先于整文类型判断（2026-11-25 行程发票）
        multi_items = _pdf_multi_invoice(image_bytes)
        if multi_items:
            log.info("pdf multi-invoice: %d invoices, %.1fs", len(multi_items), time.time() - started)
            return {"result": 1, "response": {"data": {"identify_results": multi_items}},
                    "_text": pdf_text}
        pdf_type = detect_type(pdf_text)
        # 文本层直解适用范围：VAT 系 + 通用机打 + 通行费(10507,含财政电子票据) + 出行行程单(20105)
        # （2026-11-24：10507 曾不在白名单，导致“江苏高速通行费”等退回 OCR 路径、字段全空）
        if pdf_type in ("10100", "10101", "10102", "10103", "10107", "10108", "10400",
                        "10507", "20105"):
            pdf_item = _extract_pdf_invoice(pdf_text)
            if not pdf_item or not (pdf_item.get("InvoicesDetail") or []):
                # pdftotext -layout 会按列宽把金额折行（693. / 07），此时用 PyMuPDF 文本重试（2026-11-25）
                alt_text = _pdf_text_pymupdf(image_bytes)
                if alt_text and alt_text != pdf_text:
                    alt_item = _extract_pdf_invoice(alt_text)
                    if alt_item and (alt_item.get("InvoicesDetail") or []):
                        log.info("pdf text layer via PyMuPDF recovered items=%d",
                                 len(alt_item.get("InvoicesDetail") or []))
                        pdf_item, pdf_text = alt_item, alt_text
            if pdf_item:
                log.info("pdf text layer parsed in %.1fs, type=%s, items=%d",
                         time.time() - started, pdf_item.get("type"),
                         len(pdf_item.get("InvoicesDetail") or []))
                return {"result": 1, "response": {"data": {"identify_results": [pdf_item]}}, "_text": pdf_text}
        elif pdf_type in ("10503", "10506", "10500", "10505", "10200"):
            # 非增值税票种同样优先走文本层：按类型分派到对应提取器（2026-11-24）
            items = _dispatch_extract(pdf_text, [], pdf_type)
            if items and _field_score(items) > 0:
                log.info("pdf text layer(non-VAT) parsed in %.1fs, type=%s, items=%d",
                         time.time() - started, pdf_type, len(items))
                return {"result": 1, "response": {"data": {"identify_results": items}}, "_text": pdf_text}
        else:
            log.info("pdf text layer type=%s, fall back to OCR", pdf_type)
    elif _is_pdf(image_bytes):
        # 无文本层多页 PDF（扫描件/照片拼版）：逐页渲染 + 逐页 OCR，合并去重（2026-11-25）
        merged, seen_nums, texts, npage = [], set(), [], 0

        def _iter_results(sub):
            return sub.get("response", {}).get("data", {}).get("identify_results", []) or []

        def _add(items):
            for it in items:
                num = it.get("InvoiceNumber") or it.get("number") or ""
                if num:
                    if num in seen_nums:
                        continue
                    seen_nums.add(num)
                merged.append(it)

        def _process_pages():
            nonlocal npage
            for png, pno in _iter_scan_pdf_pages(image_bytes):
                npage += 1
                try:
                    sub = recognize(png, hint, quick=True)
                except Exception:
                    log.exception("scan pdf page %d ocr failed", pno)
                    continue
                texts.append(sub.get("_text") or "")
                flat = re.sub(r"\s+", "", sub.get("_text") or "")
                want = len(set(re.findall(r"(?:发票号码|发票代码|票据号码)[:：]?([0-9]{8,20})", flat)))
                if want >= 2:
                    # 一页多张票（2x2 / 1x2 拼版、扫描件）：按空白投影切块，逐块识别（2026-11-25）
                    td = tempfile.mkdtemp(prefix="tile-")
                    try:
                        pth = os.path.join(td, "page.png")
                        with open(pth, "wb") as fh:
                            fh.write(png)
                        tiles = _split_page_tiles(pth, ocr_lines(pth, "3"), td)
                        if len(tiles) >= 2:
                            tile_items = []
                            for tp, tag in tiles:
                                try:
                                    with open(tp, "rb") as fh:
                                        tsub = recognize(fh.read(), hint, quick=True)
                                except Exception:
                                    log.exception("tile %s ocr failed", tag)
                                    continue
                                for it in _iter_results(tsub):
                                    if it.get("InvoiceNumber") or it.get("number"):
                                        tile_items.append(it)
                            if len(tile_items) >= 2:
                                log.info("scan pdf page %d: %d tiles -> %d invoices (want %d)",
                                         pno, len(tiles), len(tile_items), want)
                                _add(tile_items)
                                continue
                    finally:
                        shutil.rmtree(td, ignore_errors=True)
                # 只收「有发票号码」的结果；整页无号码时退而收有日期/金额的（避免混入纯噪声空条目）
                page_items = _iter_results(sub)
                num_items = [it for it in page_items
                             if it.get("InvoiceNumber") or it.get("number")]
                if num_items:
                    _add(num_items)
                else:
                    # 无号码的页：只保留同时有日期+销售方+金额的（真票据），丢弃小票/噪声页
                    _add([it for it in page_items
                          if it.get("InvoiceDate") and it.get("Amount")
                          and (it.get("InvoiceCompany") or it.get("seller"))])

        with _heavy_scan_slot():
            _process_pages()
        if npage:
            log.info("scan pdf: %d pages -> %d invoices, %.1fs",
                     npage, len(merged), time.time() - started)
            return {"result": 1, "response": {"data": {"identify_results": merged}},
                    "_text": "\n".join(t for t in texts if t)}

    tmpdir, path = _prepare_image(image_bytes).split("|", 1)
    try:
        lines = ocr_lines(path, "3")
        text = "\n".join(l.text for l in lines)
        type_code = detect_type(text)
        if os.getenv("OCR_EXTRA_PASS", "0") == "1" and (
                type_code in ("10500", "10505")
                or (type_code == "10506" and ("发票代码" in text or "客运" in text))):
            extra = ocr_lines(path, "11")
            seen = {l.text for l in lines}
            lines = lines + [l for l in extra if l.text not in seen]
            text = "\n".join(l.text for l in lines)
            type_code = detect_type(text)
        log.info("ocr done in %.1fs, lines=%d, type=%s", time.time() - started, len(lines), type_code)
        if not lines:
            return {"result": 1, "response": {"data": {"identify_results": []}}, "_text": text}
        result_items = _dispatch_extract(text, lines, type_code, path, tmpdir)
        # 单页多票（2x2 / 1x2 拼版扫描件）：整页只出 1 张但文本里有 ≥2 个不同发票号码时，
        # 按空白投影切块后逐块识别；切块失败或不足 2 张则保持整页结果（2026-11-26 票据3张480）
        if not quick and len(result_items) <= 1:
            _flat = re.sub(r"\s+", "", text)
            _nums = set(re.findall(r"发票号码[:：]?([0-9]{8,20})", _flat))
            if len(_nums) >= 2:
                try:
                    _tiles = _split_page_tiles(path, lines, tmpdir)
                    if len(_tiles) >= 2:
                        _titems = []
                        for tp, tag in _tiles:
                            try:
                                with open(tp, "rb") as fh:
                                    _tsub = recognize(fh.read(), hint, quick=True)
                            except Exception:
                                log.exception("tile %s ocr failed", tag)
                                continue
                            for _it in (_tsub.get("response", {}).get("data", {})
                                        .get("identify_results", []) or []):
                                if _it.get("InvoiceNumber") or _it.get("number"):
                                    _titems.append(_it)
                        if len(_titems) >= 2:
                            log.info("single-page multi-ticket: %d tiles -> %d invoices (was 1)",
                                     len(_tiles), len(_titems))
                            result_items = _titems
                except Exception:
                    log.exception("single-page tile split failed")
        # 识别失败兜底①：透视/倾斜矫正后重试（仅当号码+金额全空，正常件不受影响）（2026-11-25）
        if not quick and not _is_pdf(image_bytes) and _field_score(result_items) == 0:
            try:
                dp = _perspective_correct(path, tmpdir)
                if dp != path:
                    dl = ocr_lines(dp, "3")
                    dt = "\n".join(l.text for l in dl)
                    dtc = detect_type(dt)
                    dri = _dispatch_extract(dt, dl, dtc, dp, tmpdir)
                    if _field_score(dri) > _field_score(result_items):
                        lines, text, path, type_code, result_items = dl, dt, dp, dtc, dri
                        log.info("perspective retry recovered fields")
            except Exception:
                log.exception("perspective retry failed")
        # 识别失败兜底②：CLAHE 增强 + 锐化后重试（号码+金额全空；或出租车缺日期时）（2026-11-25）
        if not quick and not _is_pdf(image_bytes) and _needs_retry(result_items, type_code):
            try:
                ep = _enhance_for_ocr(path, tmpdir)
                if ep != path:
                    el = ocr_lines(ep, "3")
                    et = "\n".join(l.text for l in el)
                    etc = detect_type(et)
                    eri = _dispatch_extract(et, el, etc, ep, tmpdir)
                    if _field_score(eri) > _field_score(result_items):
                        lines, text, path, type_code, result_items = el, et, ep, etc, eri
                        log.info("enhance retry recovered fields")
            except Exception:
                log.exception("enhance retry failed")
        # 横拍照片兜底：号码+金额全空时，旋转 90°/180° 重试，任一方向提取到字段即采用。
        # ⚠️扫描件拼版里常混有整页旋转的照片，这一条即使 quick 模式也不能关（否则整页白读，2026-11-25）
        if not _is_pdf(image_bytes) and _field_score(result_items) == 0:
            try:
                import cv2
                img = cv2.imread(path)
                if img is not None:
                    for angle, flag in (("90", cv2.ROTATE_90_CLOCKWISE),
                                        ("270", cv2.ROTATE_90_COUNTERCLOCKWISE),
                                        ("180", cv2.ROTATE_180)):
                        rp = os.path.join(tmpdir, "rot%s.jpg" % angle)
                        cv2.imwrite(rp, cv2.rotate(img, flag))
                        rl = ocr_lines(rp, "3")
                        rt = "\n".join(l.text for l in rl)
                        tc = detect_type(rt)
                        ri = _dispatch_extract(rt, rl, tc, rp, tmpdir)
                        if _field_score(ri) > 0:
                            lines, text, path, type_code, result_items = rl, rt, rp, tc, ri
                            log.info("rotation retry (%s deg) recovered fields", angle)
                            break
            except Exception:
                log.exception("rotation retry failed")
        # 出租车点阵日期行专项兜底：标签行坐标裁带 + 红通道放大重 OCR，只并入日期字段
        if (not quick and not _is_pdf(image_bytes) and type_code == "10500"
                and result_items and not result_items[0].get("InvoiceDate")):
            try:
                got_date = _retry_taxi_date(path, tmpdir, lines)
                if got_date:
                    result_items[0]["InvoiceDate"] = got_date
                    log.info("taxi date band retry recovered: %s", got_date)
            except Exception:
                log.exception("taxi date band retry failed")
        # 非票据拒识（2026-11-25）：兜底类型 10400 且文本无任何票据要素时返回空，
        # 避免车辆仪表盘/随手拍照片被当成“通用机打发票”并凭空生成金额。
        if type_code == "10400" and not re.search(r"发票|票据|税|金额|合计|代码|号码|价税", text):
            log.info("non-invoice rejected (no invoice keywords in OCR text)")
            return {"result": 1, "response": {"data": {"identify_results": []}}, "_text": text}
        return {"result": 1, "response": {"data": {"identify_results": result_items}}, "_text": text}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def decode_image_data(image_data: str) -> bytes:
    s = image_data.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    s = re.sub(r"\s+", "", s)
    pad = len(s) % 4
    if pad:
        s += "=" * (4 - pad)
    return base64.b64decode(s)