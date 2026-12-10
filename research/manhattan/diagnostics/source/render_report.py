"""Render the editable Manhattan report text with its evaluated figures."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
import re

from PIL import Image as RasterImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TEXT = colors.HexColor("#202326")
MUTED = colors.HexColor("#3f4d52")
RULE = colors.HexColor("#c8d0d2")
ACCENT = colors.HexColor("#24576b")
PAPER = colors.HexColor("#edf1f2")
WIDTH=508


def inline(s):
    s=escape(s)
    s=re.sub(r"\*\*([^*]+)\*\*",r"<b>\1</b>",s)
    s=re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)",r"<i>\1</i>",s)
    return s.replace("−","-").replace("–","-").replace("—"," - ").replace("10⁻¹²","10<super>-12</super>")


def make_styles(fonts):
    for name, file in (("ReportSerif","DejaVuSerif.ttf"),("ReportSerifBold","DejaVuSerif-Bold.ttf"),
                       ("ReportSans","DejaVuSans.ttf"),("ReportSansBold","DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily("ReportSerif", normal="ReportSerif",bold="ReportSerifBold")
    common={"textColor":TEXT,"alignment":TA_LEFT}
    return {
        "body":ParagraphStyle("Body",fontName="ReportSerif",fontSize=10.0,leading=13.2,spaceAfter=7,**common),
        "title":ParagraphStyle("Title",fontName="ReportSansBold",fontSize=27.5,leading=31,spaceAfter=12,**common),
        "h2":ParagraphStyle("Heading",fontName="ReportSansBold",fontSize=13.3,leading=17,
                            spaceBefore=7,spaceAfter=6,keepWithNext=True,textColor=ACCENT),
        "h3":ParagraphStyle("Subheading",fontName="ReportSansBold",fontSize=10.3,leading=14,
                            spaceBefore=4,spaceAfter=6,keepWithNext=True,textColor=TEXT),
        "caption":ParagraphStyle("Caption",fontName="ReportSans",fontSize=8,leading=11,
                                 spaceBefore=5,spaceAfter=9,textColor=MUTED),
        "cell":ParagraphStyle("Cell",fontName="ReportSans",fontSize=8.4,leading=10.8,textColor=TEXT),
        "head":ParagraphStyle("Table header",fontName="ReportSansBold",fontSize=8.3,leading=10.6,textColor=TEXT)}


def table(lines, styles):
    cells=[[c.strip() for c in v.strip().strip("|").split("|")] for v in lines]
    cells=[cells[0],*cells[2:]]
    widths={2:[135,361],3:[116,190,190],4:[137,103,128,128]}.get(len(cells[0]))
    result=Table([[Paragraph(inline(c),styles["head" if i==0 else "cell"]) for c in row]
                  for i,row in enumerate(cells)],colWidths=widths,repeatRows=1,hAlign="LEFT",spaceAfter=10)
    result.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),PAPER),
        ("LINEBELOW",(0,0),(-1,0),.75,RULE),("LINEBELOW",(0,-1),(-1,-1),.6,RULE),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
        ("VALIGN",(0,0),(-1,-1),"TOP")]))
    return result


def figure(path, caption, styles):
    with RasterImage.open(path) as original:
        w,h=original.size
    scale=min(WIDTH/w,164/h)
    img=Image(str(path),width=w*scale,height=h*scale,hAlign="CENTER")
    return KeepTogether([Spacer(1,2),img,Paragraph(inline(caption),styles["caption"])])


def render(md, pdf, fonts):
    styles=make_styles(fonts)
    doc=SimpleDocTemplate(str(pdf),pagesize=letter,leftMargin=52,rightMargin=52,topMargin=44,bottomMargin=42,
                          title="When Does Next-Latent Compression Help?",author="Aditi and Sushanth")
    flow=[]
    text=md.read_text()
    if "{{" in text:
        raise ValueError("Fill all measured results before rendering.")
    blocks=re.split(r"\n\s*\n",text.strip())
    for x in blocks:
        if x=="<!-- pagebreak -->":
            flow.append(PageBreak())
        elif x.startswith("# "):
            flow.append(Paragraph(inline(x[2:]),styles["title"]))
        elif x.startswith("## "):
            flow.append(Paragraph(inline(x[3:]),styles["h2"]))
        elif x.startswith("### "):
            flow.append(Paragraph(inline(x[4:]),styles["h3"]))
        elif x.startswith("|"):
            flow.append(table(x.splitlines(),styles))
        elif x.startswith("!["):
            m=re.fullmatch(r"!\[(.*)\]\((.*)\)",x)
            flow.append(figure(md.parent/m[2],m[1],styles))
        else:
            flow.append(Paragraph("<br/>".join(inline(l.strip()) for l in x.splitlines()),styles["body"]))

    def page(c,d):
        c.setStrokeColor(RULE)
        c.setLineWidth(.55)
        c.line(52,35,560,35)
        c.setFont("ReportSans",7.5)
        c.setFillColor(MUTED)
        c.drawString(52,23,"SCIENCE OF DEEP LEARNING  /  MANHATTAN")
        c.drawRightString(560,23,f"{d.page}")
    doc.build(flow,onFirstPage=page,onLaterPages=page)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("markdown",type=Path)
    p.add_argument("pdf",type=Path)
    p.add_argument("--fonts",type=Path,required=True)
    args=p.parse_args()
    render(args.markdown,args.pdf,args.fonts)
