"""Tiny PowerPoint (.pptx) writer using only the Python standard library (+ Pillow for text measuring).
Everything it writes is plain editable PowerPoint/Google-Slides content: text boxes, shapes, tables, pictures, speaker notes.
No third-party pptx package is needed. Used by report/make_ppt.py."""
import os, re, struct, zipfile, math
from xml.sax.saxutils import escape
from PIL import ImageFont

A = "report/ppt_assets/"; TPL = "report/ppt_template/"
FONT = "Arial"
FR = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 100)
FB = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 100)
BG_DARK, NAVY, INK, MUTED, LIGHT, CARD, LINE = "0B1220", "16263F", "1B2433", "5B6778", "F4F7FB", "FFFFFF", "D5DDE8"
TEAL, TEALD, AMBER, AMBERD, ROSE, BLUE, PALE = "1FAE9F", "0F7F73", "F2A93B", "9A5F0A", "E5566B", "4C7BF4", "E6EEF8"
S_PCA, S_UMAP, S_TSNE = "8A97AB", "F2A93B", "1FAE9F"
TOTAL = 19; WARN = []; cur = [0]
SLIDES = []; MEDIA = {}
E = lambda v: int(round(v * 914400))

class Slide:
    def __init__(s): s.sp = []; s.nid = 1; s.images = []; s.bg = LIGHT; s.notes = ""
    def next_id(s): s.nid += 1; return s.nid

# ----------------------------------------------------------------------------------------------- text measuring (Arial metrics)
def tw(text, size, bold=False):
    f = FB if bold else FR
    return f.getlength(text) * size / 100 / 72

def est_height(paras, width_in, size, space_after=3, line=1.18):
    total = 0.0
    for p in paras:
        runs, indent, sz = p["runs"], p.get("indent", 0), p.get("size", size)
        w = width_in - indent; words = []
        for t, b in runs:
            for part in t.split(" "): words.append((part, b))
        lines, curw = 1, 0.0
        for part, b in words:
            wl = tw(part + " ", sz, b)
            if curw + wl > w + 1e-6 and curw > 0: lines += 1; curw = wl
            else: curw += wl
        total += lines * sz * line / 72 + p.get("after", space_after) / 72
    return total

def norm_paras(items, size, color, bullet=False):
    out = []
    for it in items:
        if isinstance(it, str): it = {"runs": [(it, False)]}
        elif isinstance(it, list): it = {"runs": [(r, False) if isinstance(r, str) else r for r in it]}
        it = dict(it); it.setdefault("bullet", bullet); it.setdefault("size", size); it.setdefault("color", color)
        it["indent"] = 0.17 if it["bullet"] else 0
        out.append(it)
    return out

# ----------------------------------------------------------------------------------------------- XML pieces
def para_xml(p, align, after):
    al = {"l": "l", "c": "ctr", "r": "r"}[align]; sz = int(round(p["size"] * 100))
    ppr = f'<a:pPr algn="{al}" marL="{E(0.17) if p["bullet"] else 0}" indent="{-E(0.17) if p["bullet"] else 0}">'
    ppr += f'<a:lnSpc><a:spcPct val="100000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="{int(round(p.get("after", after) * 100))}"/></a:spcAft>'
    ppr += '<a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>' if p["bullet"] else '<a:buNone/>'
    ppr += '</a:pPr>'
    rpr = lambda b: f'<a:rPr lang="en-US" sz="{sz}" b="{1 if b else 0}" dirty="0"><a:solidFill><a:srgbClr val="{p["color"]}"/></a:solidFill><a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
    runs = "".join(f'<a:r>{rpr(b)}<a:t>{escape(t)}</a:t></a:r>' for t, b in p["runs"] if t != "")
    if not runs: runs = f'<a:endParaRPr lang="en-US" sz="{sz}" dirty="0"/>'
    return f'<a:p>{ppr}{runs}</a:p>'

def txbody(paras, align, after, anchor, margin, tag="p:txBody"):
    anc = {"t": "t", "m": "ctr", "b": "b"}[anchor]
    body = "".join(para_xml(p, align, after) for p in paras)
    return f'<{tag}><a:bodyPr wrap="square" lIns="{E(margin)}" tIns="{E(0.03)}" rIns="{E(margin)}" bIns="{E(0.03)}" rtlCol="0" anchor="{anc}"><a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</{tag}>'

def xfrm(x, y, w, h, flip=""):
    return f'<a:xfrm{flip}><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'

def fill_ln(fill, line, lw=0.75):
    f = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    l = f'<a:ln w="{int(lw * 12700)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
    return f + l

# ----------------------------------------------------------------------------------------------- shape helpers (same API as before)
def add_text(sl, x, y, w, h, items, size=13, color=INK, bullet=False, align="l", anchor="t", after=3, margin=0.05, bold=False, name=None, check=True):
    if isinstance(items, str): items = [items]
    paras = norm_paras(items, size, color, bullet)
    for p in paras:
        if bold: p["runs"] = [(t, True) for t, b in p["runs"]]
    i = sl.next_id(); nm = escape(name or f"Text {i}")
    sl.sp.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{nm}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>{txbody(paras, align, after, anchor, margin)}</p:sp>')
    if check:
        need = est_height(paras, w - 2 * margin, size, after) + 0.06
        if need > h + 0.02: WARN.append(f"slide {cur[0]}: text box '{paras[0]['runs'][0][0][:30]}' needs {need:.2f} in, has {h:.2f}")

def _shape(sl, prst, x, y, w, h, fill, line, radius=None, name=None, text=None):
    i = sl.next_id(); nm = escape(name or f"Shape {i}")
    av = "<a:avLst/>"
    if prst == "roundRect":
        adj = min(50000, int(radius * 1.5 / max(min(w, h), 0.01) * 100000)); av = f'<a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst>'
    tx = text if text else '<p:txBody><a:bodyPr rtlCol="0" anchor="ctr"/><a:lstStyle/><a:p><a:endParaRPr lang="en-US" dirty="0"/></a:p></p:txBody>'
    sl.sp.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{nm}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="{prst}">{av}</a:prstGeom>{fill_ln(fill, line)}</p:spPr>{tx}</p:sp>')

def card(sl, x, y, w, h, fill=CARD, line=LINE, radius=0.06, name=None):
    _shape(sl, "roundRect", x, y, w, h, fill, line, radius, name)

def rect(sl, x, y, w, h, fill, name=None):
    _shape(sl, "rect", x, y, w, h, fill, None, None, name)

def dot(sl, cx, cy, r, color, line=None):
    _shape(sl, "ellipse", cx - r, cy - r, 2 * r, 2 * r, color, line)

def pill(sl, x, y, w, h, text, fill, color, size=11, bold=True):
    paras = norm_paras([[(text, bold)]], size, color)
    tx = txbody(paras, "c", 0, "m", 0.05)
    _shape(sl, "roundRect", x, y, w, h, fill, None, h / 2, text=tx)
    if tw(text, size, bold) > w - 0.1: WARN.append(f"slide {cur[0]}: pill '{text}' too wide")

def line(sl, x1, y1, x2, y2, color=MUTED, width=1.5, arrow=False, dash=False, both=False):
    i = sl.next_id(); flip = ""
    if x2 < x1: flip += ' flipH="1"'
    if y2 < y1: flip += ' flipV="1"'
    ends = ('<a:prstDash val="dash"/>' if dash else '') + ('<a:headEnd type="triangle"/>' if both else '') + ('<a:tailEnd type="triangle"/>' if arrow else '')
    sl.sp.append(f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{i}" name="Line {i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>{xfrm(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), flip)}<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{int(width * 12700)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{ends}</a:ln></p:spPr></p:cxnSp>')

def png_size(path):
    with open(path, "rb") as f: d = f.read(24)
    return struct.unpack(">II", d[16:24])

def picture(sl, path, x, y, w=None, h=None):
    pw, ph = png_size(A + path)
    if w and not h: h = w * ph / pw
    if h and not w: w = h * pw / ph
    if path not in MEDIA: MEDIA[path] = f"image{len(MEDIA) + 1}.png"
    rid = f"rId{3 + len(sl.images)}"; sl.images.append((rid, MEDIA[path]))
    i = sl.next_id()
    sl.sp.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="Picture {i}" descr="{escape(path)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')

def table(sl, x, y, colw, rows, size=11, header=True, hfill=NAVY, hcolor="FFFFFF", fills=(CARD, "F1F5FA"), maxbottom=7.0, bold_first=False, name=None, after=2, first_color=INK):
    nr, nc = len(rows), len(colw); pad = 0.07
    rows = [[([c] if isinstance(c, list) and c and isinstance(c[0], tuple) else c) for c in r] for r in rows]
    cells = []; heights = []
    for ri, row in enumerate(rows):
        hmax = 0; crow = []
        for ci, cell in enumerate(row):
            hd = header and ri == 0
            paras = norm_paras(cell if isinstance(cell, list) else [cell], size, hcolor if hd else (first_color if ci == 0 else INK))
            for p in paras:
                if hd or (bold_first and ci == 0): p["runs"] = [(t, True) for t, _ in p["runs"]]
            hmax = max(hmax, est_height(paras, colw[ci] - 2 * pad, size, after) + 0.1); crow.append(paras)
        cells.append(crow); heights.append(hmax)
    total = sum(heights); i = sl.next_id()
    grid = "".join(f'<a:gridCol w="{E(w)}"/>' for w in colw); trs = ""
    for ri, crow in enumerate(cells):
        hd = header and ri == 0; fillc = hfill if hd else fills[(ri - (1 if header else 0)) % 2]; tcs = ""
        for ci, paras in enumerate(crow):
            body = "".join(para_xml(p, "l", after) for p in paras)
            bd = "".join(f'<a:{s} w="6350"><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill></a:{s}>' for s in ("lnL", "lnR", "lnT", "lnB"))
            tcs += f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{body}</a:txBody><a:tcPr marL="{E(pad)}" marR="{E(pad)}" marT="{E(0.04)}" marB="{E(0.04)}" anchor="ctr">{bd}<a:solidFill><a:srgbClr val="{fillc}"/></a:solidFill></a:tcPr></a:tc>'
        trs += f'<a:tr h="{E(heights[ri])}">{tcs}</a:tr>'
    sl.sp.append(f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="{escape(name or "Table " + str(i))}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(sum(colw))}" cy="{E(total)}"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr/><a:tblGrid>{grid}</a:tblGrid>{trs}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')
    if y + total > maxbottom + 0.01: WARN.append(f"slide {cur[0]}: table bottom {y + total:.2f} > {maxbottom}")
    return total

def new_slide(title, tag=None, dark=False, notes=""):
    sl = Slide(); SLIDES.append(sl); cur[0] += 1; sl.bg = BG_DARK if dark else LIGHT; sl.notes = notes
    if title: add_text(sl, 0.5, 0.3, 10.7, 0.95, title, size=27, color="FFFFFF" if dark else NAVY, bold=True, anchor="m", name="Title")
    if tag: pill(sl, 11.25, 0.5, 1.6, 0.34, tag, TEAL if not dark else TEALD, "FFFFFF", size=11)
    add_text(sl, 0.5, 7.12, 6, 0.28, "Path Explorer  ·  Graphics project, IISc", size=10, color=MUTED if not dark else "9AA7BB", check=False)
    add_text(sl, 11.8, 7.12, 1.05, 0.28, f"{cur[0]} / {TOTAL}", size=10, color=MUTED if not dark else "9AA7BB", align="r", check=False)
    return sl

def head(sl, x, y, w, text, color=NAVY, size=14):
    return add_text(sl, x, y, w, 0.34, text, size=size, color=color, bold=True)

# ----------------------------------------------------------------------------------------------- bar charts drawn from editable shapes
def fmtv(fmt, v):
    return f"{v:,.0f}" if fmt == "#,##0" else (f"{v:.3f}" if fmt == "0.000" else f"{v:.1f}")

def bar_chart(sl, x, y, w, h, title, cats, series, colors, log=False, fmt="#,##0", maxv=None, minv=None, size=10, legend=False):
    add_text(sl, x, y, w, 0.5, title, size=12, color=NAVY, bold=True, align="c", anchor="m", check=False)
    lab_w, right, axis_h = 1.0, 0.65, 0.28; leg_h = 0.3 if legend else 0
    px, pw, py = x + lab_w, w - lab_w - right, y + 0.58; ph = h - 0.58 - axis_h - leg_h
    if log:
        hi = math.log10(maxv); ticks = [10 ** k for k in range(0, int(round(hi)) + 1)]; pos = lambda v: math.log10(max(v, 1)) / hi
    else:
        hi = maxv; step = 0.2 if maxv <= 1.5 else 20; ticks = [round(k * step, 2) for k in range(0, int(maxv / step + 1e-9) + 1)]; pos = lambda v: v / maxv
    for t in ticks:
        gx = px + pos(t) * pw
        line(sl, gx, py, gx, py + ph, color="E3E9F2", width=0.75)
        lab = f"{t:,.0f}" if (log or step >= 1) else f"{t:.1f}"
        add_text(sl, gx - 0.4, py + ph + 0.02, 0.8, 0.24, lab, size=9, color=MUTED, align="c", margin=0, check=False)
    line(sl, px, py, px, py + ph, color=LINE, width=1)
    n = len(cats); gh = ph / n; bh = gh * 0.78 / len(series)
    for ci, c in enumerate(cats):
        gy = py + ci * gh
        add_text(sl, x, gy, lab_w - 0.06, gh, c, size=size, align="r", anchor="m", margin=0, check=False)
        for si, (sn, vals) in enumerate(series):
            v = vals[ci]; by = gy + gh * 0.11 + si * bh; bw = max(pos(v) * pw, 0.02)
            rect(sl, px, by, bw, bh * 0.92, colors[si], name=f"bar {sn} {c}")
            add_text(sl, px + bw + 0.04, by - 0.03, 0.75, bh + 0.06, fmtv(fmt, v), size=size - 1, anchor="m", margin=0, check=False)
    if legend:
        names = [n_ for n_, _ in series]; wid = [0.3 + tw(n_, size) + 0.25 for n_ in names]; lx = x + (w - sum(wid)) / 2; ly = y + h - leg_h + 0.04
        for n_, wd, c in zip(names, wid, colors):
            rect(sl, lx, ly + 0.07, 0.14, 0.14, c); add_text(sl, lx + 0.18, ly, wd - 0.18, 0.28, n_, size=size, anchor="m", margin=0, check=False); lx += wd

# ----------------------------------------------------------------------------------------------- package writer
NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
HDR = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
RT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"

def rels(items):
    return HDR + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(f'<Relationship Id="{i}" Type="{t}" Target="{g}"/>' for i, t, g in items) + '</Relationships>'

def scale43(xml):
    xml = re.sub(r'(<a:off x=")(\d+)(")', lambda m: m.group(1) + str(int(int(m.group(2)) * 4 / 3)) + m.group(3), xml)
    return re.sub(r'(<a:ext cx=")(\d+)(")', lambda m: m.group(1) + str(int(int(m.group(2)) * 4 / 3)) + m.group(3), xml)

def save(out, title, author):
    z = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED); n = len(SLIDES); parts = []
    files = []
    def W(name, data): files.append((name, data if isinstance(data, bytes) else data.encode("utf8")))
    ctypes = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>', '<Default Extension="xml" ContentType="application/xml"/>', '<Default Extension="png" ContentType="image/png"/>']
    ov = lambda pn, ct: f'<Override PartName="{pn}" ContentType="application/vnd.openxmlformats-officedocument.{ct}"/>'
    over = [ov("/ppt/presentation.xml", "presentationml.presentation.main+xml"), ov("/ppt/presProps.xml", "presentationml.presProps+xml"), ov("/ppt/viewProps.xml", "presentationml.viewProps+xml"), ov("/ppt/tableStyles.xml", "presentationml.tableStyles+xml"),
            ov("/ppt/slideMasters/slideMaster1.xml", "presentationml.slideMaster+xml"), ov("/ppt/notesMasters/notesMaster1.xml", "presentationml.notesMaster+xml"), ov("/ppt/theme/theme1.xml", "theme+xml"), ov("/ppt/theme/theme2.xml", "theme+xml"),
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>', ov("/docProps/app.xml", "extended-properties+xml")]
    # fixed template parts
    for k in range(1, 12): over.append(ov(f"/ppt/slideLayouts/slideLayout{k}.xml", "presentationml.slideLayout+xml"))
    W("_rels/.rels", rels([("rId1", RT + "officeDocument", "ppt/presentation.xml"), ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"), ("rId3", RT + "extended-properties", "docProps/app.xml")]))
    W("docProps/core.xml", HDR + f'<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{escape(title)}</dc:title><dc:creator>{escape(author)}</dc:creator><dcterms:created xsi:type="dcterms:W3CDTF">2026-11-30T00:00:00Z</dcterms:created></cp:coreProperties>')
    W("docProps/app.xml", HDR + f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office PowerPoint</Application><Slides>{n}</Slides></Properties>')
    # template parts (master + layouts scaled to 16:9, theme fonts -> Arial)
    for k in range(1, 12):
        W(f"ppt/slideLayouts/slideLayout{k}.xml", scale43(open(f"{TPL}slideLayouts/slideLayout{k}.xml", encoding="utf8").read()))
        W(f"ppt/slideLayouts/_rels/slideLayout{k}.xml.rels", open(f"{TPL}slideLayouts/_rels/slideLayout{k}.xml.rels", encoding="utf8").read())
    W("ppt/slideMasters/slideMaster1.xml", scale43(open(f"{TPL}slideMasters/slideMaster1.xml", encoding="utf8").read()))
    W("ppt/slideMasters/_rels/slideMaster1.xml.rels", open(f"{TPL}slideMasters/_rels/slideMaster1.xml.rels", encoding="utf8").read())
    th = open(f"{TPL}theme/theme1.xml", encoding="utf8").read()
    th = re.sub(r'(<a:majorFont>\s*<a:latin typeface=")[^"]*(")', r'\1Arial\2', th); th = re.sub(r'(<a:minorFont>\s*<a:latin typeface=")[^"]*(")', r'\1Arial\2', th)
    W("ppt/theme/theme1.xml", th); W("ppt/theme/theme2.xml", open(f"{TPL}theme/theme2.xml", encoding="utf8").read())
    W("ppt/notesMasters/notesMaster1.xml", open(f"{TPL}notesMasters/notesMaster1.xml", encoding="utf8").read())
    W("ppt/notesMasters/_rels/notesMaster1.xml.rels", open(f"{TPL}notesMasters/_rels/notesMaster1.xml.rels", encoding="utf8").read())
    for f in ("tableStyles.xml", "presProps.xml", "viewProps.xml"): W(f"ppt/{f}", open(TPL + f, encoding="utf8").read())
    # presentation.xml
    base = open(TPL + "presentation_base.xml", encoding="utf8").read(); dts = re.search(r"<p:defaultTextStyle>.*?</p:defaultTextStyle>", base, re.S).group(0)
    sld = "".join(f'<p:sldId id="{256 + i}" r:id="rId{7 + i}"/>' for i in range(n))
    W("ppt/presentation.xml", HDR + f'<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId6"/></p:notesMasterIdLst><p:sldIdLst>{sld}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/>{dts}</p:presentation>')
    W("ppt/_rels/presentation.xml.rels", rels([("rId1", RT + "slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", RT + "presProps", "presProps.xml"), ("rId3", RT + "viewProps", "viewProps.xml"), ("rId4", RT + "theme", "theme/theme1.xml"), ("rId5", RT + "tableStyles", "tableStyles.xml"), ("rId6", RT + "notesMaster", "notesMasters/notesMaster1.xml")] + [(f"rId{7 + i}", RT + "slide", f"slides/slide{i + 1}.xml") for i in range(n)]))
    # slides + notes
    for i, sl in enumerate(SLIDES, 1):
        tree = '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>' + "".join(sl.sp)
        W(f"ppt/slides/slide{i}.xml", HDR + f'<p:sld {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{sl.bg}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>{tree}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')
        W(f"ppt/slides/_rels/slide{i}.xml.rels", rels([("rId1", RT + "slideLayout", "../slideLayouts/slideLayout7.xml"), ("rId2", RT + "notesSlide", f"../notesSlides/notesSlide{i}.xml")] + [(rid, RT + "image", f"../media/{m}") for rid, m in sl.images]))
        ntxt = f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(sl.notes)}</a:t></a:r></a:p>' if sl.notes else '<a:p><a:endParaRPr lang="en-US"/></a:p>'
        W(f"ppt/notesSlides/notesSlide{i}.xml", HDR + f'<p:notes {NS}><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" sz="quarter" idx="3"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{ntxt}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')
        W(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", rels([("rId1", RT + "notesMaster", "../notesMasters/notesMaster1.xml"), ("rId2", RT + "slide", f"../slides/slide{i}.xml")]))
        over += [ov(f"/ppt/slides/slide{i}.xml", "presentationml.slide+xml"), ov(f"/ppt/notesSlides/notesSlide{i}.xml", "presentationml.notesSlide+xml")]
    for src, nm in MEDIA.items(): W(f"ppt/media/{nm}", open(A + src, "rb").read())
    z.writestr("[Content_Types].xml", HDR + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + "".join(ctypes) + "".join(over) + "</Types>")
    for name, data in files: z.writestr(name, data)
    z.close()
