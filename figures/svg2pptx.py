# -*- coding: utf-8 -*-
"""
SVG → PowerPoint 可编辑转换器（针对 fig2_architecture.svg）

设计原则：
1. 不贴图。每个 SVG 元素映射为原生 PPT 形状（矩形/椭圆/任意多边形/文本框），
   文字是真文字，可在 PowerPoint 里直接改字、改色、改字号。
2. 按 SVG 的 <g id="..."> 分组，PPT 里每个面板是一个组合形状，可整体移动/缩放。
3. 尺寸 1:1：SVG viewBox 单位是 pt，PPT 页面也按 pt 设（183mm × 202.4mm）。
4. 曲线（Q/T 贝塞尔）按 12 段折线近似；箭头用 PPT 原生线箭头或独立三角形。

用法：python svg2pptx.py figures/fig2_architecture.svg figures/fig2_architecture.pptx
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

EMU_PER_PT = 12700
SVG_NS = "http://www.w3.org/2000/svg"

# ---------------------------------------------------------------- 基础工具
def pt(v):
    """pt → EMU"""
    return Emu(int(round(float(v) * EMU_PER_PT)))


def hexcolor(s):
    """'#fce4b0' → RGBColor"""
    if not s or s == "none":
        return None
    s = s.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    return RGBColor.from_string(s.upper())


def tag(el):
    return el.tag.split("}")[-1]


def set_alpha(fill_elm, alpha):
    """给 solidFill 加透明度（0..1，1=不透明）"""
    srgb = fill_elm.find(qn("a:srgbClr"))
    if srgb is None:
        return
    a = srgb.makeelement(qn("a:alpha"), {"val": str(int(alpha * 100000))})
    srgb.append(a)


def no_fill(shape):
    shape.fill.background()


def solid_fill(shape, color, alpha=1.0):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if alpha < 1.0:
        set_alpha(shape.fill._xPr.find(qn("a:solidFill")), alpha)


def set_line(shape, color, width_pt, dash=None):
    if color is None or width_pt <= 0:
        shape.line.fill.background()
        return
    shape.line.color.rgb = color
    shape.line.width = pt(width_pt)
    if dash:
        ln = shape.line._get_or_add_ln()
        for old in ln.findall(qn("a:prstDash")):
            ln.remove(old)
        d = ln.makeelement(qn("a:prstDash"), {"val": dash})
        # prstDash 必须排在 solidFill 之后
        ln.append(d)


def add_arrowhead(shape, kind="triangle", size="sm"):
    """给线条末端加原生 PPT 箭头（可在 PPT 里改样式）。

    注意：PowerPoint 对细线箭头有最小渲染尺寸，"med" 在 0.5–0.8pt 线上会
    显得过大（实测约 6–8pt），会压到相邻的 13pt 门框。所以默认用 "sm"。
    """
    ln = shape.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"),
                          {"type": kind, "w": size, "len": size})
    ln.append(tail)


# ---------------------------------------------------------------- 路径解析
def parse_path(d):
    """把 SVG path d 拆成若干子路径，每个子路径是 [(x,y), ...] 折线点列。

    支持 M/L/Q/T/Z。Q/T 二次贝塞尔按 12 段采样。
    """
    tokens = re.findall(r"[MLQTZ]|-?\d+\.?\d*(?:[eE][-+]?\d+)?", d)
    subpaths, cur = [], []
    i = 0
    cmd = None
    pen = None          # 当前点
    last_ctrl = None    # 上一个二次贝塞尔控制点（用于 T）
    n = len(tokens)

    def num(k):
        return float(tokens[k])

    while i < n:
        tk = tokens[i]
        if tk in "MLQTZ":
            cmd = tk
            i += 1
            if cmd == "Z":
                if cur:
                    cur.append(cur[0])
                    subpaths.append(cur)
                    cur = []
                pen = None
                last_ctrl = None
            continue

        if cmd == "M":
            x, y = num(i), num(i + 1); i += 2
            if cur:
                subpaths.append(cur)
            cur = [(x, y)]
            pen = (x, y)
            last_ctrl = None
            cmd = "L"                      # 后续隐式为 L

        elif cmd == "L":
            x, y = num(i), num(i + 1); i += 2
            cur.append((x, y))
            pen = (x, y)
            last_ctrl = None

        elif cmd == "Q":
            cx, cy, x, y = num(i), num(i + 1), num(i + 2), num(i + 3); i += 4
            p0 = pen
            for k in range(1, 13):
                f = k / 12.0
                cur.append(((1 - f) ** 2 * p0[0] + 2 * (1 - f) * f * cx + f * f * x,
                            (1 - f) ** 2 * p0[1] + 2 * (1 - f) * f * cy + f * f * y))
            pen = (x, y)
            last_ctrl = (cx, cy)

        elif cmd == "T":
            x, y = num(i), num(i + 1); i += 2
            p0 = pen
            if last_ctrl is None:
                cx, cy = p0
            else:
                cx, cy = 2 * p0[0] - last_ctrl[0], 2 * p0[1] - last_ctrl[1]
            for k in range(1, 13):
                f = k / 12.0
                cur.append(((1 - f) ** 2 * p0[0] + 2 * (1 - f) * f * cx + f * f * x,
                            (1 - f) ** 2 * p0[1] + 2 * (1 - f) * f * cy + f * f * y))
            pen = (x, y)
            last_ctrl = (cx, cy)
        else:
            i += 1

    if cur:
        subpaths.append(cur)
    return subpaths


def is_straight(pts):
    return len(pts) == 2


# ---------------------------------------------------------------- 形状构建
class Builder:
    def __init__(self, shapes, scale=1.0):
        self.shapes = shapes
        self.scale = scale

    def P(self, v):
        """SVG 坐标 → EMU（含缩放）"""
        return pt(float(v) * self.scale)

    # ---- 矩形 ----
    def rect(self, el):
        x = float(el.get("x", 0)); y = float(el.get("y", 0))
        w = float(el.get("width", 0)); h = float(el.get("height", 0))
        rx = float(el.get("rx", 0))
        if w <= 0 or h <= 0:
            return None
        shp_type = MSO_SHAPE.ROUNDED_RECTANGLE if rx > 0 else MSO_SHAPE.RECTANGLE
        shp = self.shapes.add_shape(shp_type, self.P(x), self.P(y), self.P(w), self.P(h))
        if rx > 0:
            # 圆角半径按短边的比例设置（PPT 的 adj 值是 0..0.5）
            try:
                adj = min(0.5, rx / min(w, h))
                shp.adjustments[0] = adj
            except Exception:
                pass
        shp.shadow.inherit = False
        fill = el.get("fill", "#000000")
        if fill == "none":
            no_fill(shp)
        else:
            solid_fill(shp, hexcolor(fill), float(el.get("opacity", 1.0)))
        stroke = el.get("stroke")
        sw = float(el.get("stroke-width", 0) or 0)
        dash = "dash" if el.get("stroke-dasharray") else None
        set_line(shp, hexcolor(stroke), sw * self.scale, dash)
        shp.text_frame.word_wrap = False
        return shp

    # ---- 圆 ----
    def circle(self, el):
        cx = float(el.get("cx", 0)); cy = float(el.get("cy", 0))
        r = float(el.get("r", 0))
        shp = self.shapes.add_shape(MSO_SHAPE.OVAL, self.P(cx - r), self.P(cy - r),
                                    self.P(2 * r), self.P(2 * r))
        shp.shadow.inherit = False
        fill = el.get("fill", "#000000")
        if fill == "none":
            no_fill(shp)
        else:
            solid_fill(shp, hexcolor(fill), float(el.get("opacity", 1.0)))
        set_line(shp, hexcolor(el.get("stroke")),
                 float(el.get("stroke-width", 0) or 0) * self.scale)
        return shp

    # ---- 路径 ----
    def path(self, el):
        d = el.get("d", "")
        stroke = el.get("stroke")
        sw = float(el.get("stroke-width", 0) or 0)
        fill = el.get("fill", "none")
        dash = "dash" if el.get("stroke-dasharray") else None
        has_arrow = bool(el.get("marker-end"))
        made = []
        for pts in parse_path(d):
            if len(pts) < 2:
                continue
            # 单段直线 + 箭头 → 用原生线条，箭头可在 PPT 里改样式
            if is_straight(pts) and has_arrow:
                (x0, y0), (x1, y1) = pts
                shp = self.shapes.add_connector(1, self.P(x0), self.P(y0),
                                                self.P(x1), self.P(y1))
                set_line(shp, hexcolor(stroke), sw * self.scale, dash)
                add_arrowhead(shp)
                made.append(shp)
                continue
            # 其余 → 任意多边形（折线近似曲线）
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            ox, oy = min(xs), min(ys)
            b = self.shapes.build_freeform(self.P(pts[0][0]), self.P(pts[0][1]), 1.0)
            b.add_line_segments([(self.P(px), self.P(py)) for px, py in pts[1:]],
                                close=False)
            shp = b.convert_to_shape(pt(0), pt(0))
            shp.shadow.inherit = False
            if fill == "none":
                no_fill(shp)
            else:
                solid_fill(shp, hexcolor(fill), float(el.get("opacity", 1.0)))
            set_line(shp, hexcolor(stroke), sw * self.scale, dash)
            if has_arrow:
                # 多段路径的箭头：单独加一个三角形
                (x0, y0), (x1, y1) = pts[-2], pts[-1]
                import math
                ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
                # 注意：L/Wd 与坐标都必须是 SVG 单位，统一走 self.P() 缩放。
                # （早期版本这里误用 pt()，导致 2x 版三角形位置没有翻倍，
                #   被错误渲染到左上角 (a) 面板里。）
                L, Wd = 3.6, 2.8
                tri = self.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,
                                            self.P(x1 - L / 2), self.P(y1 - Wd / 2),
                                            self.P(L), self.P(Wd))
                tri.rotation = ang + 90
                tri.shadow.inherit = False
                solid_fill(tri, hexcolor(stroke))
                set_line(tri, None, 0)
                made.append(tri)
            made.append(shp)
        return made

    # ---- 文本 ----
    def text(self, el, use_shape=True):
        """文字承载方式：

        use_shape=True  → 用无填充无边框的矩形自选图形承载文字（推荐）。
                          PowerPoint 的文本框在某些字号下会在框内渲染一个
                          「文本溢出/自动调整」小三角标记（实测 2x 版 13.6pt 时出现，
                          加宽文本框无效），自选图形不会。
        use_shape=False → 用原生文本框。
        """
        s = (el.text or "").strip()
        if not s:
            return None
        k = self.scale
        x = float(el.get("x", 0)) * k; y = float(el.get("y", 0)) * k
        fs = float(el.get("font-size", 6)) * k
        anchor = el.get("text-anchor", "start")
        bold = el.get("font-weight") == "bold"

        # 估算文本宽度。Arial Regular 约 0.52 em、Arial Bold 约 0.58 em。
        est = len(s) * fs * (0.58 if bold else 0.52)
        box_w = est * 1.40
        if anchor == "middle":
            left = x - box_w / 2; align = PP_ALIGN.CENTER
        elif anchor == "end":
            left = x - box_w; align = PP_ALIGN.RIGHT
        else:
            left = x; align = PP_ALIGN.LEFT

        # SVG 的 y 是基线；文本框顶 ≈ 基线 - 1.0 em。
        # 框高必须给足：PowerPoint 在框高小于行高（≈1.2 em，含 leading）时会
        # 在框右上角渲染一个「文本被裁剪」小三角标记（实测 2x 版 13.6pt 时出现，
        # 加宽框无效，加高框才消除）。给 2.0 em 留足余量。
        top = y - fs * 1.0
        box_h = fs * 2.0

        if use_shape:
            tb = self.shapes.add_shape(MSO_SHAPE.RECTANGLE, pt(left), pt(top),
                                       pt(box_w), pt(box_h))
            no_fill(tb)
            set_line(tb, None, 0)
            tb.shadow.inherit = False
        else:
            tb = self.shapes.add_textbox(pt(left), pt(top), pt(box_w), pt(box_h))

        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        # 关闭一切 autofit，避免 PowerPoint 打开时重算框尺寸导致文字位移
        bodyPr = tf._txBody.bodyPr
        for t in ("a:spAutoFit", "a:normAutofit"):
            for e in bodyPr.findall(qn(t)):
                bodyPr.remove(e)
        bodyPr.append(bodyPr.makeelement(qn("a:noAutofit"), {}))

        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = 1.0
        run = p.add_run()
        run.text = s
        f = run.font
        f.name = "Arial"
        f.size = Pt(fs)
        f.bold = bold
        f.color.rgb = hexcolor(el.get("fill", "#1a202c"))
        # 东亚/复杂文种字体也设成 Arial，避免符号回退到宋体
        rPr = run._r.get_or_add_rPr()
        for tagname in ("a:ea", "a:cs"):
            rPr.append(rPr.makeelement(qn(tagname), {"typeface": "Arial"}))
        return tb


# ---------------------------------------------------------------- 主流程
def convert(svg_path, pptx_path, scale=1.0):
    """scale>1 时整体放大（页面、形状、字号同步），方便在 PowerPoint 里编辑。

    5.5pt 是投稿尺寸要求，但在 PPT 里编辑时偏小；scale=2 得到 11–13.6pt 的编辑版。
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()
    vb = [float(v) for v in root.get("viewBox").split()]
    W, H = vb[2] * scale, vb[3] * scale

    prs = Presentation()
    prs.slide_width = pt(W)
    prs.slide_height = pt(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])   # 空白版式

    # 背景纯白
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, pt(W), pt(H))
    solid_fill(bg, hexcolor("#ffffff"))
    set_line(bg, None, 0)
    bg.shadow.inherit = False

    top = Builder(slide.shapes, scale)
    stats = {"rect": 0, "circle": 0, "path": 0, "text": 0, "group": 0}

    def walk(el, builder):
        for ch in el:
            t = tag(ch)
            if t == "defs":
                continue
            if t == "g":
                # 每个 <g> → 一个 PPT 组合形状，方便整体移动
                grp = builder.shapes.add_group_shape()
                stats["group"] += 1
                sub = Builder(grp.shapes, scale)
                walk(ch, sub)
                continue
            if t == "rect":
                if builder.rect(ch) is not None:
                    stats["rect"] += 1
            elif t == "circle":
                builder.circle(ch); stats["circle"] += 1
            elif t == "path":
                builder.path(ch); stats["path"] += 1
            elif t == "text":
                if builder.text(ch) is not None:
                    stats["text"] += 1

    walk(root, top)

    prs.save(pptx_path)
    return W, H, stats


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "figures/fig2_architecture.svg"
    dst = sys.argv[2] if len(sys.argv) > 2 else "figures/fig2_architecture.pptx"
    sc = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    W, H, st = convert(src, dst, sc)
    print(f"已生成 {dst}  (scale={sc})")
    print(f"页面 {W:.2f} x {H:.2f} pt  ({W/72*25.4:.1f} x {H/72*25.4:.1f} mm)")
    print(f"形状统计：矩形 {st['rect']} | 圆 {st['circle']} | 路径 {st['path']} "
          f"| 文本 {st['text']} | 分组 {st['group']}")
