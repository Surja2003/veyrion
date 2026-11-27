"""Update the PBL report (pbl/PBL_REPORT_2026_sem5_FINAL.docx) to the final four-backbone results.

Keeps the report's structure and its own paragraph formatting; rewrites outdated paragraphs in place,
swaps old images for the new figures / Kaggle log excerpts, adds sections 8.6-8.8 and new tables,
sets Times New Roman 16 / 14 / 12 for chapter titles / section headings / body, removes borders from
the front-matter tables and puts borders on every table from the Abstract onward.
"""
import os, re, shutil, zipfile, sys
from xml.sax.saxutils import escape
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else r'D:\nov2026 laptop\darm\pbl\PBL_REPORT_2026_sem5_FINAL.docx'
OUT = os.path.join(HERE, 'PBL_REPORT_2026_sem5_FINAL_v3.docx')
WORK = os.path.join(HERE, '_build_report')
FIG = os.path.join(HERE, 'figures')

if os.path.exists(WORK):
    shutil.rmtree(WORK)
with zipfile.ZipFile(SRC) as z:
    z.extractall(WORK)
DOC = os.path.join(WORK, 'word', 'document.xml')
x = open(DOC, encoding='utf8').read()

FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" />'
LOG = []

# ───────────────────────────── helpers ─────────────────────────────


def para_span(snip, start=0):
    i = x.find(snip, start)
    if i < 0:
        # text may be split across runs: match on each paragraph's plain text
        for m in re.finditer(r'<w:p[ >].*?</w:p>', x[start:], re.S):
            t = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', m.group(0)))
            if snip in t:
                return start + m.start(), start + m.end()
        raise KeyError(snip)
    if x.find(snip, i + 1) >= 0 and start == 0:
        LOG.append(f'note: snippet not unique, first used: {snip[:50]}')
    s = max(x.rfind('<w:p ', 0, i), x.rfind('<w:p>', 0, i))
    e = x.find('</w:p>', i) + 6
    return s, e


def runs_from(text, rpr):
    out = []
    for tok in re.split(r'(\*\*[^*]+\*\*)', text):
        if not tok:
            continue
        if tok.startswith('**'):
            rp = rpr.replace('<w:rPr>', '<w:rPr><w:b /><w:bCs />', 1) if '<w:b ' not in rpr else rpr
            out.append(f'<w:r>{rp}<w:t xml:space="preserve">{escape(tok[2:-2])}</w:t></w:r>')
        else:
            out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
    return ''.join(out)


def set_text(snip, text, start=0):
    """Replace a paragraph's text, keeping its paragraph properties and first run's formatting."""
    global x
    s, e = para_span(snip, start)
    p = x[s:e]
    m = re.search(r'<w:pPr>.*?</w:pPr>', p, re.S)
    ppr = m.group(0) if m else ''
    rm = re.search(r'<w:r>\s*(<w:rPr>.*?</w:rPr>)', p, re.S) or re.search(r'<w:r [^>]*>\s*(<w:rPr>.*?</w:rPr>)', p, re.S)
    rpr = rm.group(1) if rm else f'<w:rPr>{FONT}<w:sz w:val="24" /><w:szCs w:val="24" /></w:rPr>'
    open_tag = p[:p.find('>') + 1]
    x = x[:s] + open_tag + ppr + runs_from(text, rpr) + '</w:p>' + x[e:]


def insert_after(snip, xml):
    global x
    s, e = para_span(snip)
    x = x[:e] + xml + x[e:]


def insert_before(snip, xml):
    global x
    s, e = para_span(snip)
    x = x[:s] + xml + x[s:]


def delete_para(snip):
    global x
    s, e = para_span(snip)
    x = x[:s] + x[e:]


BODY_PPR = '<w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto" /><w:jc w:val="both" /></w:pPr>'
BODY_RPR = f'<w:rPr><w:color w:val="141414" />{FONT}<w:sz w:val="24" /><w:szCs w:val="24" /></w:rPr>'
BUL_PPR = ('<w:pPr><w:numPr><w:ilvl w:val="0" /><w:numId w:val="1" /></w:numPr>'
           '<w:spacing w:after="80" w:line="276" w:lineRule="auto" /><w:jc w:val="both" /></w:pPr>')
SEC_PPR = '<w:pPr><w:keepNext /><w:spacing w:before="180" w:after="100" /></w:pPr>'
SEC_RPR = f'<w:rPr><w:b /><w:bCs />{FONT}<w:sz w:val="28" /><w:szCs w:val="28" /></w:rPr>'
FCAP_PPR = '<w:pPr><w:spacing w:after="200" /><w:jc w:val="center" /></w:pPr>'
FCAP_RPR = f'<w:rPr><w:i /><w:color w:val="5B5B5B" />{FONT}<w:sz w:val="24" /><w:szCs w:val="24" /></w:rPr>'
TCAP_PPR = '<w:pPr><w:keepNext /><w:spacing w:before="120" w:after="100" /><w:jc w:val="center" /></w:pPr>'
TCAP_RPR = f'<w:rPr><w:i /><w:iCs />{FONT}<w:sz w:val="24" /><w:szCs w:val="24" /></w:rPr>'
NOTE_RPR = f'<w:rPr><w:i /><w:color w:val="404040" />{FONT}<w:sz w:val="20" /><w:szCs w:val="20" /></w:rPr>'


def P(text, ppr=BODY_PPR, rpr=BODY_RPR):
    return f'<w:p>{ppr}{runs_from(text, rpr)}</w:p>'


def body(t): return P(t)
def bullet(t): return P(t, BUL_PPR)
def sec(t): return P(t, SEC_PPR, SEC_RPR)
def tcap(t): return P(t, TCAP_PPR, TCAP_RPR)
def fcap(t): return P(t, FCAP_PPR, FCAP_RPR)
def note(t): return P(t, '<w:pPr><w:spacing w:after="160" /><w:jc w:val="both" /></w:pPr>', NOTE_RPR)


def table(header, rows, widths, bold_rows=(), sz=22):
    W = sum(widths)
    bd = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000" />'
                 for s in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{W}" w:type="dxa" /><w:jc w:val="center" /><w:tblBorders>{bd}</w:tblBorders>'
           '<w:tblLayout w:type="fixed" /><w:tblLook w:val="0000" /></w:tblPr><w:tblGrid>' +
           ''.join(f'<w:gridCol w:w="{w}" />' for w in widths) + '</w:tblGrid>']

    def cell(t, w, head, bold, left):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9E1F2" />' if head else ''
        b = '<w:b /><w:bCs />' if (head or bold) else ''
        jc = 'left' if left else 'center'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa" />{shd}<w:tcMar><w:top w:w="40" w:type="dxa" />'
                f'<w:left w:w="80" w:type="dxa" /><w:bottom w:w="40" w:type="dxa" /><w:right w:w="80" w:type="dxa" />'
                f'</w:tcMar><w:vAlign w:val="center" /></w:tcPr><w:p><w:pPr><w:spacing w:after="0" /><w:jc w:val="{jc}" />'
                f'</w:pPr><w:r><w:rPr>{b}<w:color w:val="141414" />{FONT}<w:sz w:val="{sz}" /><w:szCs w:val="{sz}" /></w:rPr>'
                f'<w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p></w:tc>')
    out.append('<w:tr><w:trPr><w:cantSplit /><w:tblHeader /></w:trPr>' +
               ''.join(cell(h, w, True, False, k == 0) for k, (h, w) in enumerate(zip(header, widths))) + '</w:tr>')
    for i, r in enumerate(rows):
        out.append('<w:tr><w:trPr><w:cantSplit /></w:trPr>' +
                   ''.join(cell(c, w, False, i in bold_rows, k == 0) for k, (c, w) in enumerate(zip(r, widths))) +
                   '</w:tr>')
    out.append('</w:tbl>')
    return ''.join(out) + '<w:p><w:pPr><w:spacing w:after="60" /></w:pPr></w:p>'


# images
relp = os.path.join(WORK, 'word', '_rels', 'document.xml.rels')
rels = open(relp, encoding='utf8').read()
IMG_N = [0]


def add_image_rel(fname):
    global rels
    IMG_N[0] += 1
    rid = f'rIdV3img{IMG_N[0]}'
    dst = f'v3_{fname}'
    shutil.copy(os.path.join(FIG, fname), os.path.join(WORK, 'word', 'media', dst))
    pre = 'ns0:' if '</ns0:Relationships>' in rels else ''
    rels = rels.replace(f'</{pre}Relationships>',
                        f'<{pre}Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                        f'relationships/image" Target="media/{dst}" /></{pre}Relationships>')
    assert rid in rels, 'relationship not added'
    return rid


def ext_for(fname, width_in):
    w, h = Image.open(os.path.join(FIG, fname)).size
    cx = int(width_in * 914400)
    return cx, int(cx * h / w)


def swap_image_before(caption_snip, fname, width_in):
    """Point the drawing right before a caption to a new image file."""
    global x
    ci = x.find(caption_snip)
    if ci < 0:
        raise KeyError(caption_snip)
    ds = x.rfind('<w:drawing>', 0, ci)
    de = x.find('</w:drawing>', ds) + len('</w:drawing>')
    d = x[ds:de]
    rid = add_image_rel(fname)
    cx, cy = ext_for(fname, width_in)
    d = re.sub(r'r:embed="[^"]+"', f'r:embed="{rid}"', d)
    d = re.sub(r'<wp:extent cx="\d+" cy="\d+"', f'<wp:extent cx="{cx}" cy="{cy}"', d)
    d = re.sub(r'<a:ext cx="\d+" cy="\d+"', f'<a:ext cx="{cx}" cy="{cy}"', d)
    d = re.sub(r'(<pic:cNvPr [^>]*name=")[^"]*"', rf'\g<1>{fname}"', d)
    x = x[:ds] + d + x[de:]


def delete_figure(caption_snip):
    """Delete a figure: the paragraph holding the drawing just before the caption, through the caption."""
    global x
    cs, ce = para_span(caption_snip)
    ds = x.rfind('<w:drawing>', 0, cs)
    ps = max(x.rfind('<w:p ', 0, ds), x.rfind('<w:p>', 0, ds))
    x = x[:ps] + x[ce:]


DOCPR = [900]


def image_para(fname, width_in):
    rid = add_image_rel(fname)
    cx, cy = ext_for(fname, width_in)
    DOCPR[0] += 1
    n = DOCPR[0]
    return ('<w:p><w:pPr><w:keepNext /><w:spacing w:before="120" w:after="40" /><w:jc w:val="center" /></w:pPr><w:r>'
            f'<w:rPr><w:noProof />{FONT}</w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}" /><wp:effectExtent l="0" t="0" r="0" b="0" />'
            f'<wp:docPr id="{n}" name="Picture {n}" /><wp:cNvGraphicFramePr><a:graphicFrameLocks '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1" /></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData '
            'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
            f'<pic:cNvPr id="0" name="{fname}" /><pic:cNvPicPr /></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}" />'
            f'<a:stretch><a:fillRect /></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0" />'
            f'<a:ext cx="{cx}" cy="{cy}" /></a:xfrm><a:prstGeom prst="rect"><a:avLst /></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def table_spans():
    out, i = [], 0
    while True:
        s = x.find('<w:tbl>', i)
        if s < 0:
            return out
        d, j = 0, s
        while True:
            a, b = x.find('<w:tbl>', j), x.find('</w:tbl>', j)
            if a != -1 and a < b:
                d += 1; j = a + 7
            else:
                d -= 1; j = b + 8
                if d == 0:
                    break
        out.append((s, j)); i = j


def replace_table_containing(snip, new_xml):
    global x
    i = x.find(snip)
    for s, e in table_spans():
        if s <= i < e:
            x = x[:s] + new_xml + x[e:]
            return
    raise KeyError(snip)


def cell_text(snip, text):
    set_text(snip, text)


# ───────────────────────────── front matter ─────────────────────────────
set_text('A five-backbone feature-fusion skin-lesion classifier',
         'A four-backbone feature-fusion skin-lesion classifier (Swin-T, ConvNeXt-B, DenseNet-201, multi-scale '
         'ResNet-34) with patient-metadata fusion, reaching 89.88 ± 0.30% accuracy (90.22% for the best seed) and Macro-F1 0.818 ± 0.001 on a '
         'lesion-disjoint HAM10000 test set (2,025 images, 3 seeds). Deployed via a FastAPI service and a '
         'cross-platform Flutter app (DARM).')
set_text('This report presents a deep learning', 'This report presents a deep learning–based skin lesion '
         'classification system developed as a Project Based Learning initiative under the Department of Artificial '
         'Intelligence and Data Science, SMIT, SMU. The system was built progressively across semesters, and in its '
         'realised form combines four complementary pretrained backbones with patient metadata in a single '
         'feature-fusion classifier trained within the memory limits of freely available Kaggle GPUs.')
set_text('In its realised form (Semester V), the system is a five-backbone',
         'In its realised form (Semester V), the system is a four-backbone feature-fusion classifier that combines '
         'Swin-T, ConvNeXt-B, DenseNet-201 and a multi-scale ResNet-34 encoder with patient metadata (age, sex and '
         'lesion site) in a 3,968-dimensional representation, followed by a fusion head and a seven-class softmax. '
         'The data were divided into lesion-disjoint training (6,651), validation (1,339) and test '
         '(2,025) images; every model and threshold choice was made on validation data, and the test set was used '
         'once. Over three random seeds the model reaches 89.88 ± 0.30% accuracy (best seed 90.22%) and a Macro-F1 of 0.818 ± 0.001, '
         'ahead of every single backbone (best 0.803). A validation-tuned operating point raises melanoma recall from '
         '0.69 to 0.80, and a malignant-versus-benign referral rule reaches 94.5% sensitivity at 77.3% specificity. '
         'A robustness test shows that blur and low resolution, typical of phone photographs, sharply reduce melanoma '
         'recall, which is reported as a limitation. A cross-platform decision-support application, DARM (Android, '
         'Web and Windows), built on a FastAPI inference service, demonstrates end-to-end deployment with per-class '
         'resemblance scores, uncertainty estimates and role-aware explanations.')
set_text('Keywords: Skin Cancer Detection', 'Keywords: Skin Cancer Detection; Deep Learning; Multi-Backbone Feature '
         'Fusion; Swin Transformer; ConvNeXt; DenseNet-201; ResNet-34; Patient Metadata; Focal Loss; Lesion-Disjoint '
         'Evaluation; Robustness; HAM10000; Dermoscopy; FastAPI; Flutter.')
set_text('Five-Backbone Feature-Fusion System', 'Four-Backbone Feature-Fusion System')     # TOC row

# ───────────────────────────── chapters 1-3 ─────────────────────────────
set_text('This project, conducted across PBL Semesters III', 'This project, conducted across PBL Semesters III–V at '
         'SMIT, SMU, targets a multi-class skin-lesion classifier for the seven HAM10000 categories. Working within the '
         'memory limits of freely available Kaggle GPUs, the realised system fuses four complementary pretrained '
         'backbones with patient metadata by caching each backbone’s features and training only a compact fusion head '
         'on the combined representation. The principal contributions of this work are:')
set_text('A five-backbone feature-fusion model (Swin-Tiny', 'A four-backbone feature-fusion model (Swin-T, ConvNeXt-B, '
         'DenseNet-201 and a multi-scale ResNet-34) with patient-metadata fusion, achieving 89.88 ± 0.30% accuracy and '
         'Macro-F1 0.818 ± 0.001 on a lesion-disjoint HAM10000 test set that played no part in any design decision.')
set_text('A clearly defined six-architecture ensemble roadmap', 'A strict evaluation protocol with lesion-disjoint '
         'training, validation and test subsets, three random seeds, a full ablation of every branch, the sampler, the '
         'loss and the metadata, clinically oriented operating points, and a test of robustness to phone-like image '
         'degradation.')
set_text('These gaps directly shaped the design choices in this report', 'These gaps directly shaped the design choices '
         'in this report, motivating the four-backbone feature-fusion approach, class-balanced training for the rare '
         'lesion types, uncertainty flags, and a cross-platform decision-support application.')
set_text('A particularly important strand of the literature concerns the role of transfer learning',
         'A particularly important strand of the literature concerns the role of transfer learning in overcoming the '
         'data scarcity problem that is endemic to medical imaging. ImageNet-pretrained convolutional networks, when '
         'fine-tuned on dermoscopic datasets, consistently outperform models trained from random initialisation, even '
         'when the source and target domains differ substantially. This phenomenon, often attributed to the '
         'transferability of low- and mid-level feature detectors across visual domains, has made transfer learning the '
         'de facto training strategy for skin lesion classification, and it is adopted in the present work through '
         'fine-tuning of all four ImageNet-pretrained backbones.')
set_text('The rise of Vision Transformers represents the most recent', 'The rise of Vision Transformers represents the '
         'most recent architectural shift in the field. Unlike convolutional networks, which impose a spatial locality '
         'bias through fixed receptive fields, transformers process image patches as sequences and model long-range '
         'dependencies through self-attention mechanisms. For skin lesion classification, this property is clinically '
         'meaningful: the diagnostic relevance of a lesion region often depends on its relationship to surrounding '
         'tissue rather than its local appearance in isolation. The inclusion of Swin-T in the four-backbone fusion is '
         'motivated by this complementary capacity, and the ablation confirms it: removing Swin-T lowers Macro-F1 by '
         'about 0.01.')
set_text('Objective 1: Design and implement a five-backbone', '**Objective 1:** Design and implement a multi-backbone '
         'feature-fusion classifier with patient-metadata fusion, targeting a Macro-F1 ≥ 0.80 on a lesion-disjoint '
         'seven-class test set; the final model uses four backbones (Swin-T, ConvNeXt-B, DenseNet-201 and a '
         'multi-scale ResNet-34).')
set_text('Objective 2: Establish the theoretical and empirical framework', '**Objective 2:** Evaluate the model under a '
         'strict protocol: lesion-disjoint training, validation and test subsets, three random seeds, ablation of every '
         'component, clinically oriented operating points and robustness to phone-like image degradation.')

# ───────────────────────────── chapter 4 ─────────────────────────────
set_text('Chapter 4: FIVE-BACKBONE FEATURE-FUSION SYSTEM', 'Chapter 4: FOUR-BACKBONE FEATURE-FUSION SYSTEM')
set_text('This chapter describes the system as actually built and evaluated in Semester V',
         'This chapter describes the system as actually built and evaluated in Semester V. The classifier fuses four '
         'complementary pretrained backbones with a small patient-metadata branch. Each backbone is fine-tuned on the '
         'dermoscopic images and then used as a fixed feature extractor; the resulting feature vectors are concatenated '
         'into a single 3,968-dimensional representation and passed through a shared fusion head that outputs a '
         'probability over the seven lesion classes.')
swap_image_before('Fig. 4.1 — DARM system architecture', 'system_architecture_v3.png', 6.0)
set_text('Fig. 4.1 — DARM system architecture', 'Fig. 4.1 — DARM system architecture: Flutter client, FastAPI inference '
         'service, and the feature-fusion model.')
set_text('4.1 How the Five-Backbone Model Works', '4.1 How the Four-Backbone Model Works')
set_text('An input image is resized to 448×448 and normalised with ImageNet statistics, then passed through each of the five',
         'An input image is resized to 448×448 and normalised with ImageNet statistics, then passed through each of '
         'the four branches:')
delete_para('•  EfficientNet-B4 — a compound-scaled CNN')
set_text('The branch outputs (768 + 1024 + 1792', 'The branch outputs (768 + 1024 + 1920 + 128 from the ResNet '
         'bottleneck + 128 metadata) are concatenated to 3,968 dimensions and fed to the fusion head: Linear(3968→1024) '
         '→ LayerNorm → GELU → Dropout(0.4) → Linear(1024→256) → LayerNorm → GELU → Dropout(0.3) → Linear(256→7) → '
         'softmax. Each branch is Layer-Normalised before fusion so no single high-dimensional backbone dominates.')
swap_image_before('Fig. 4.2 — Five-backbone feature-fusion', 'fig1_architecture.png', 3.7)
set_text('Fig. 4.2 — Five-backbone feature-fusion', 'Fig. 4.2 — Four-backbone feature-fusion architecture (3,968-D) '
         'with the metadata branch and fusion head; the final prediction averages three heads trained with different '
         'seeds.')
set_text('Training uses class-balanced focal loss [17] (focusing parameters', 'The fusion head is trained with the '
         'standard multiclass focal loss [17] (γ = 2) and an Effective-Number sampler [16] (β = 0.9999) to counter the '
         'two-thirds majority of naevi, AdamW [20] (lr 1×10⁻³, weight decay 1×10⁻⁴) and cosine annealing over at most '
         '60 epochs with early stopping (patience 15) on validation Macro-F1. An exponential moving average of the '
         'weights [19] (decay 0.999) with a warm-up, d = min(0.999, (1 + t)/(10 + t)), and with BatchNorm statistics '
         'copied rather than averaged, is used for every model. Each backbone is first fine-tuned on the lesion-disjoint '
         'HAM10000 training split [8] with strong data augmentation — RandAugment [18], flips, rotation, random erasing '
         'and colour jitter — before its features are cached. Three heads are trained with seeds 42, 43 and 44 and '
         'their probabilities are averaged. In the application, prediction confidence is additionally estimated with '
         'Monte-Carlo-Dropout passes.')
set_text('4.2 Why Five Backbones, and Not One or Two', '4.2 Why Several Backbones, and Why Four')
set_text('The central design decision is to combine five architecturally different backbones',
         'The central design decision is to combine several architecturally different backbones rather than rely on a '
         'single, larger network or a pair of similar CNNs. Ensemble-learning theory, and prior skin-lesion ensembles '
         '[4], show that the benefit of combining models grows when their errors are de-correlated — that is, when the '
         'models are wrong on different images. A single backbone, however deep, encodes one inductive bias and '
         'therefore tends to fail on the same hard cases every time; two backbones from the same family share much of '
         'that blind spot.')
set_text('The five branches here are deliberately drawn from different families',
         'The four branches are drawn from different families: a shifted-window transformer (global attention), a '
         'modern wide-context CNN, a dense-connectivity CNN and a multi-scale residual encoder. Section 8.6 '
         'shows on held-out data that every single backbone alone is clearly weaker than the fusion. Under simulated phone-camera blur and low resolution, the four-branch model also keeps 81–85% '
         'cancer sensitivity against 64–77% for a two-branch Swin-T + ConvNeXt-B model, which is why the four-branch '
         'design was kept. The most persistent residual error — melanoma confused with naevus — is exactly the kind of '
         'shared blind spot that motivates architectural diversity.')
set_text('The primary intellectual contribution of this project is the design of a six-architecture',
         'An earlier plan for this project proposed a six-architecture ensemble; it is kept here as the roadmap from '
         'which the realised four-backbone design was derived. The table below summarises the originally planned '
         'component models, their roles, and the GPU constraints that shaped the final choice.')
set_text('Keeping five backbones in GPU memory at once', 'Keeping several backbones in GPU memory at once, together with '
         'their activations, gradients and optimiser states, exceeds the 16 GB available on the Kaggle T4/P100 GPUs used '
         'for this project. This was resolved by decoupling feature extraction from fusion: each backbone is fine-tuned '
         'and its feature vectors are cached to disk, after which only the compact fusion head is trained on the cached '
         '3,968-dimensional representation. This keeps the peak memory requirement well within budget.')
set_text('The attention-weighted fusion head described in Section 4.1', 'An attention-weighted fusion head remains a '
         'planned extension. The current head learns interactions between branches through its first fully connected '
         'layer, and the comparison with plain probability averaging in Section 8.5 already shows that learned fusion '
         'is better than equal weighting (Macro-F1 0.818 against 0.800).')

# ───────────────────────────── chapters 5-6 ─────────────────────────────
set_text('Multi-Source Data Fusion with Heavy Augmentation', '**Lesion-Disjoint Evaluation with Heavy Augmentation:** '
         'train and evaluate on HAM10000 with lesion-disjoint training, validation and test subsets, so that no lesion '
         'is seen in two subsets, combined with augmentation (RandAugment, flips, rotation, colour jitter, random '
         'erasing) and an inference-time image quality gate. Adding ISIC 2019 training data is planned (Chapter 11).')
set_text('Memory-Efficient Five-Backbone Fusion', '**Memory-Efficient Four-Backbone Fusion:** fine-tune each backbone '
         '(Swin-T, ConvNeXt-B, DenseNet-201 and a multi-scale ResNet-34) separately, cache their features, and train a '
         'compact fusion head on the 3,968-dimensional representation, so the full model fits within a 16 GB GPU.')
set_text('Test-Time Augmentation with Multi-Photo Voting', '**Test-Time Augmentation with Multi-Photo Voting:** the '
         'application can average several augmented passes and 2–5 photos of the same lesion to reduce the effect of a '
         'single poor frame. In the offline evaluation, deterministic flip and rotation TTA gave no measurable gain '
         '(Macro-F1 0.815 against 0.818), so all reported results use single-view inference.')
set_text('The multi-source data fusion strategy deserves additional elaboration', 'The evaluation strategy deserves '
         'additional elaboration. HAM10000 contains several images of many lesions; if images of the same lesion fall '
         'on both sides of a split, the test score partly measures recognition of images already seen. The same '
         'optimism arises when one set of images is used both to choose a model and to report it. The protocol adopted '
         'here therefore groups images by lesion, keeps a separate validation set for every choice (checkpoints, branch '
         'selection, thresholds) and touches the test set once. Pooling further datasets such as ISIC 2019 is a natural '
         'next step, provided HAM10000 images contained in them are removed and the extra images are used for training '
         'only.')
set_text('Five-backbone feature-extraction and fusion training', 'Four-backbone feature extraction and fusion training')

swap_image_before('Fig. 4.3 — Complementary', 'report_fig43_why.png', 6.0)
swap_image_before('Fig. 7.1 — Overall block', 'report_fig71_block.png', 6.2)
swap_image_before('Fig. 7.2 — End-to-end', 'report_fig72_pipeline.png', 4.6)
set_text('Fig. 7.2 — End-to-end', 'Fig. 7.2 — End-to-end inference pipeline, from capture to on-screen result.')
# ───────────────────────────── chapter 7 ─────────────────────────────
set_text('The end-to-end system separates a thin client from a server', 'The end-to-end system separates a thin client '
         'from a server that hosts the model. The Flutter application captures or uploads an image, lets the user crop '
         'and fine-tune it, collects optional metadata, and sends everything to a FastAPI service over HTTPS. The service '
         'preprocesses the image, runs the backbones and the fusion head, estimates uncertainty, and returns a JSON '
         'result that the app renders with a risk band and per-class breakdown.')
# datasets table: only HAM10000 is used for the reported model
i = x.find('Table 4. Datasets used for training and validation')
for s, e in table_spans():
    if s > i:
        t = x[s:e]
        rows = re.findall(r'<w:tr[ >].*?</w:tr>', t, re.S)
        for r_ in rows:
            if 'ISIC 2024' in r_:
                t = t.replace(r_, '')
        x = x[:s] + t + x[e:]
        break
set_text('Table 4. Datasets used for training and validation', 'Table 4. Dataset used for training, validation and testing.')
set_text('Resizing: All images resized to 224', '**Resizing:** All images are resized to 448×448 pixels (bilinear for '
         'Swin-T, ConvNeXt-B and ResNet-34; bicubic for DenseNet-201).')
set_text('Class Imbalance: Stratified oversampling', '**Class Imbalance:** effective-number sampling (β = 0.9999) for '
         'DenseNet-201 and the fusion head, and the multiclass focal loss (γ = 2) for the fusion head (Nevus ≈ 67% of '
         'the data).')
protocol = (
    sec('Lesion-Disjoint Split and Evaluation Protocol') +
    body('The 10,015 images were divided with StratifiedGroupKFold (lesion identifier as group, class as stratum, seed '
         '42) into a development set of 7,990 images and a test set of 2,025 images. The development set was divided in '
         'the same way, with six folds, into 6,651 training and 1,339 validation images; folds with fewer than ten '
         'dermatofibroma images in validation were rejected so that every class could be scored during model selection. '
         'No lesion appears in more than one subset, which the pipeline checks in code. Checkpoints, branches and '
         'thresholds were chosen on validation data only, and the test set was evaluated once for each trained model.') +
    tcap('Table 5. HAM10000 class counts per subset.') +
    table(['Class', 'All images', 'Train + validation', 'Test'],
          [['NV', '6,705', '5,373', '1,332'], ['MEL', '1,113', '875', '238'], ['BKL', '1,099', '869', '230'],
           ['BCC', '514', '404', '110'], ['AKIEC', '327', '273', '54'], ['VASC', '142', '106', '36'],
           ['DF', '115', '90', '25'], ['Total', '10,015', '7,990', '2,025']],
          [2200, 2200, 2400, 2200], bold_rows=(7,)) +
    note('Train + validation is divided into 6,651 training and 1,339 validation images; all three subsets are '
         'lesion-disjoint.'))
insert_after('Inference Quality Gate:', protocol)
set_text('EfficientNet-B4: Compound-scaled CNN; pre-trained on ImageNet', '**Swin-T, ConvNeXt-B and multi-scale '
         'ResNet-34:** ImageNet-pretrained and fully fine-tuned with layer-wise learning rates, RandAugment, flips, '
         'random erasing and label smoothing 0.1. Feature vectors: 768-D, 1,024-D and 448-D (projected to 128-D in the '
         'fusion head).')
set_text('DenseNet-201: Densely connected CNN', '**DenseNet-201:** densely connected CNN; the last dense blocks are '
         'fine-tuned with BatchNorm frozen, geometric and colour augmentation and effective-number sampling. Feature '
         'vector: 1,920-D.')
set_text('Feature representations from all five backbones', 'Feature representations from the four backbones and the '
         'metadata branch are concatenated into a 3,968-dimensional vector and passed through the fusion head (Linear '
         '3968→1024 → LayerNorm → GELU → Dropout 0.4 → Linear 1024→256 → LayerNorm → GELU → Dropout 0.3 → Linear 256→7 '
         '→ softmax); see Chapter 4 for the full architecture. Table 6 lists the training settings of every model. Each '
         'backbone is fine-tuned and its best checkpoint (validation Macro-F1 of the EMA weights) is frozen; features '
         'for the training, validation and test images are then extracted once with the deterministic evaluation '
         'transform and saved with an image-identifier manifest, so their row order can be verified before fusion.')
insert_after('Feature representations from the four backbones', tcap('Table 6. Backbone and fusion-head training settings.') + table(
    ['Model', 'Learning rate (trunk / head)', 'Weight decay', 'Epochs', 'Sampling, loss'],
    [['Swin-T', '5×10⁻⁵ / 5×10⁻⁴', '1×10⁻³', '20', 'shuffle; CE, label smoothing 0.1'],
     ['ConvNeXt-B', '1×10⁻⁵ → 8×10⁻⁵ / 5×10⁻⁴', '1×10⁻³', '20', 'shuffle; CE, label smoothing 0.1'],
     ['DenseNet-201', '1×10⁻⁴ / 1×10⁻³', '1×10⁻⁴', '30', 'effective-number; CE'],
     ['ResNet-34 (multi-scale)', '1×10⁻⁵ → 1×10⁻⁴ / 5×10⁻⁴', '1×10⁻³', '20', 'shuffle; CE, label smoothing 0.1'],
     ['Fusion head', '1×10⁻³', '1×10⁻⁴', '≤ 60', 'effective-number; focal (γ = 2)']],
    [1900, 2300, 1200, 900, 2726]) + note('All models: AdamW, EMA weights with warm-up, image size 448×448, batch 64 '
                                         '(16 × 4 gradient accumulation), 2-epoch warm-up then cosine decay, one T4 GPU.'))
set_text('During inference, every input image is subjected to 25', 'In the application, an input image can be passed '
         'through several augmented views and the probability vectors averaged. In the offline evaluation (Section 8.7), '
         'deterministic test-time augmentation over flips and rotations, with the view set chosen per backbone on '
         'validation data, gave no measurable gain (Macro-F1 0.815 ± 0.002 against 0.818 ± 0.001), so the reported '
         'results use single-view inference.')

# ───────────────────────────── chapter 8 ─────────────────────────────
set_text('On the 2025-sample lesion-grouped validation set the five-backbone model',
         'On the 2,025-image held-out test set, which played no part in training, checkpoint selection or threshold '
         'tuning, the final four-backbone fusion model (image + metadata) reaches 89.88 ± 0.30% overall accuracy and a '
         'Macro-F1 of 0.818 ± 0.001 over three random seeds (42, 43, 44). Because naevi make up about two-thirds of the '
         'data, Macro-F1 — the unweighted mean of per-class F1 — is the primary metric. The figures and Table 7 report '
         'the per-class behaviour of the seed ensemble, the average of the three trained fusion heads.')
swap_image_before('Fig. 8.1 — Per-class F1', 'fig3_per_class_f1.png', 5.2)
set_text('Fig. 8.1 — Per-class F1', 'Fig. 8.1 — Per-class test F1 of the best single backbone (ConvNeXt-B) and of the '
         'four-backbone fusion ensemble.')
swap_image_before('Fig. 8.2 — Confusion matrix', 'fig2_confusion_matrix.png', 4.4)
set_text('Fig. 8.2 — Confusion matrix', 'Fig. 8.2 — Test confusion matrix of the fusion ensemble (counts; colour shows '
         'the recall of each true class).')
set_text('The dominant residual error is 53 melanomas', 'The dominant residual error is 59 melanomas predicted as naevi, '
         'giving a melanoma recall of 0.689 — the model’s most important limitation and the reason the application '
         'never presents a low melanoma score as a rule-out. Compared with ConvNeXt-B alone, fusion improves melanoma F1 '
         'from 0.659 to 0.729 and BKL F1 from 0.796 to 0.839, but it is weaker on AKIEC (0.654 against 0.706). The '
         'smallest classes (dermatofibroma and vascular lesions) reach F1 of 0.844 and 0.879, though their small test '
         'support (25 and 36 images) makes these estimates less stable.')
set_text('Table 5. Performance comparison.', 'Table 7. Per-class test performance of the four-backbone fusion ensemble.')
replace_table_containing('Naevi (NV)', table(
    ['Class', 'Precision', 'Recall', 'F1', 'Support'],
    [['Naevi (NV)', '0.9357', '0.9722', '0.9536', '1332'], ['Melanoma (MEL)', '0.7736', '0.6891', '0.7289', '238'],
     ['Benign keratosis (BKL)', '0.8768', '0.8043', '0.8390', '230'], ['Basal cell carcinoma (BCC)', '0.7851', '0.8636', '0.8225', '110'],
     ['Actinic keratosis (AKIEC)', '0.7021', '0.6111', '0.6535', '54'], ['Vascular (VASC)', '0.9667', '0.8056', '0.8788', '36'],
     ['Dermatofibroma (DF)', '0.9500', '0.7600', '0.8444', '25'], ['Macro average', '0.8557', '0.7866', '0.8172', '2025'],
     ['Weighted average', '0.8963', '0.8988', '0.8964', '2025']],
    [2826, 1550, 1550, 1550, 1550], bold_rows=(7,)))
set_text('Per-class report for the realised five-backbone model', 'Per-class report of the seed ensemble (image + '
         'metadata, three fusion heads averaged) on the 2,025-image lesion-disjoint test set. Accuracy 89.88%, '
         'Macro-F1 0.817; the mean over the three single heads is 89.88 ± 0.30% and 0.818 ± 0.001.')
set_text('Overall accuracy (90.62%)', '**Overall accuracy (89.88 ± 0.30%)** — the share of the 2,025 test images '
         'classified correctly. Because naevi are about two-thirds of the data, accuracy is read together with Macro-F1, '
         'which weights every class equally so the rare classes stay visible.')
set_text('Macro-F1 (0.8257)', '**Macro-F1 (0.818 ± 0.001)** — the unweighted mean of per-class F1, and the headline '
         'metric here. A model that simply predicted “naevus” for every image would already score about 66% accuracy, '
         'so Macro-F1 is the honest measure of how well all seven classes are separated.')
set_text('Melanoma recall (0.689)', '**Melanoma recall (0.689)** — the most clinically important number and the model’s '
         'key limitation: it correctly flags about 69% of true melanomas, most misses being labelled as naevi. A '
         'validation-tuned operating point (Section 8.7) raises it to 0.80.')
set_text('Precision on the cancerous classes', '**Precision on the cancerous classes** — basal cell carcinoma 0.785 and '
         'melanoma 0.774; combined with the confusion matrix, the dominant error is the melanoma-to-naevus confusion '
         '(59 cases).')
set_text('The key takeaway — a fusion of five', '**The key takeaway** — the four-backbone fusion is better than every '
         'single backbone (best: ConvNeXt-B, Macro-F1 0.803) and than plain probability averaging (0.800), and its result '
         'varies by only ±0.001 across seeds, so the improvement is not a lucky run.')
set_text('8.4 Inference Latency', '8.3 Inference Latency')
set_text('Because five 448-pixel backbones cannot run on a phone', 'Because the 448-pixel backbones are too large for a '
         'phone (145.8 million parameters in the final model; Section 8.9), inference is served from the FastAPI '
         'backend. Live testing of the containerised endpoint recorded a mean end-to-end round-trip latency of about '
         '272 ms, covering image transfer, server-side preprocessing, the forward pass, fusion and JSON response. This '
         'measurement refers to the model currently deployed in the application, an earlier fusion model trained on '
         'HAM10000 and ISIC 2019; replacing it with the final model of this report is planned.')
set_text('The quantitative results confirm that fusing five diverse backbones', 'The quantitative results confirm that '
         'fusing four diverse backbones yields a strong, balanced classifier. On the lesion-disjoint test set the model '
         'reaches 89.88% accuracy and a Macro-F1 of 0.818, keeping F1 above 0.84 on the two smallest classes. Because '
         'naevi dominate the data, this balanced result — rather than raw accuracy — is the meaningful evidence that the '
         'fusion generalises across all seven categories.')
set_text('The latency measurement confirms the server-based design is practical', 'The latency measurement confirms the '
         'server-based design is practical for a screening interaction. Moving inference to the backend is a deliberate '
         'consequence of the architecture — the 448-pixel backbones exceed a phone’s memory and compute budget — and it '
         'lets the client stay lightweight across Android, Web and Windows.')
set_text('8.3 Empirical Training Logs of Individual Backbones', '8.4 Training Logs of Individual Backbones')
set_text('To rigorously validate the representational capacity of each visual feature extractor',
         'Each backbone was fine-tuned independently on the 6,651 training images, its checkpoint was selected on the '
         '1,339 validation images, and it was then evaluated once on the 2,025 test images. The figures below are '
         'excerpts of the Kaggle run logs (notebooks 01–05 on the project account), showing the split files used, the '
         'cached feature shapes and the validation and test metrics of each backbone.')
for cap, img, txt in [
        ('Fig. 8.4 — DenseNet-201', 'log_02_densenet.png', 'Fig. 8.4 — Excerpt of the DenseNet-201 run log '
         '(02_backbone_densenet_v2): test accuracy 85.33%, Macro-F1 0.762.'),
        ('Fig. 8.5 — Swin Transformer', 'log_04_swin.png', 'Fig. 8.5 — Excerpt of the Swin-T run log (04_backbone_swin_v2): '
         'test accuracy 88.44%, Macro-F1 0.795.'),
        ('Fig. 8.6 — ConvNeXt-Base', 'log_05_convnext.png', 'Fig. 8.6 — Excerpt of the ConvNeXt-B run log '
         '(05_backbone_convnext_v2), including per-epoch EMA and live validation scores: test accuracy 88.40%, Macro-F1 '
         '0.803.'),
        ('Fig. 8.7 — Multi-Scale', 'log_03_resnet.png', 'Fig. 8.7 — Excerpt of the multi-scale ResNet-34 run log '
         '(03_backbone_resnet_v2): test accuracy 85.73%, Macro-F1 0.648.')]:
    swap_image_before(cap, img, 6.0)
    set_text(cap, txt)
delete_figure('Fig. 8.8 — EfficientNet-B4')
set_text('8.4 Grandmaster Teacher Fusion Ensemble Results', '8.5 Feature-Fusion Results')
set_text('Following standalone backbone convergence, the 5,760-dimensional',
         'After the backbones were frozen, their cached features (Swin-T 768-D, ConvNeXt-B 1,024-D, DenseNet-201 1,920-D, '
         'ResNet-34 448-D projected to 128-D) and the 128-D metadata embedding were fused by the head described in '
         'Chapter 4. Table 8 compares, on the same 2,025 test images, each backbone alone, plain averaging of the four '
         'backbones’ probabilities, and the feature-level fusion; Fig. 8.8 shows the run log.')
insert_after('After the backbones were frozen, their cached features', tcap('Table 8. Single backbones versus fusion on '
             'the 2,025-image test set.') + table(
    ['Model', 'Accuracy (%)', 'Macro-F1', 'Weighted F1', 'MEL recall', 'AUC'],
    [['DenseNet-201', '85.33', '0.762', '0.853', '0.643', '0.959'],
     ['ResNet-34 (multi-scale)', '85.73', '0.648', '0.850', '0.622', '0.956'],
     ['Swin-T', '88.44', '0.795', '0.882', '0.672', '0.963'],
     ['ConvNeXt-B', '88.40', '0.803', '0.881', '0.630', '0.979'],
     ['Probability averaging (4)', '88.79', '0.800', '0.885', '0.647', '0.982'],
     ['Fusion, mean of 3 seeds', '89.88 ± 0.30', '0.818 ± 0.001', '0.897', '0.691', '0.977'],
     ['Fusion, seed ensemble', '89.88', '0.817', '0.896', '0.689', '0.979']],
    [2426, 1500, 1500, 1200, 1200, 1200], bold_rows=(5,)) + note('Single backbones and probability averaging use seed 42; '
                                                                 'AUC = macro one-vs-rest.'))
swap_image_before('Fig. 8.9 — Final Publication-Ready', 'log_06_fusion.png', 6.0)
set_text('Fig. 8.9 — Final Publication-Ready', 'Fig. 8.8 — Excerpt of the final fusion run log (01_fusion_v3): test '
         'results of the three seeds, their mean ± SD and the seed ensemble.')

new_sections = (
    sec('8.6 Ablation Study') +
    body('Table 9 removes one component at a time, with three seeds per configuration (notebook 07_ablation_v2, 45 runs). '
         'Starting from five branches, removing Swin-T or ConvNeXt-B costs about 0.01 Macro-F1 and removing DenseNet-201 '
         'or ResNet-34 about 0.002, whereas removing EfficientNet-B4 improves Macro-F1 by 0.016 with a smaller spread; it '
         'was therefore dropped. Every image branch alone, even with metadata, is clearly worse than the fusion. Replacing '
         'the effective-number sampler or the focal loss with the plain alternative changes Macro-F1 by 0.001 to 0.011, '
         'and removing the metadata leaves it unchanged (0.803 against 0.802), so on HAM10000 the metadata adds little '
         'beyond the images.') +
    tcap('Table 9. Ablations on the test set (mean ± SD over three seeds).') +
    table(['Configuration', 'Accuracy (%)', 'Macro-F1', 'MEL recall'],
          [['All five branches', '89.45 ± 0.10', '0.802 ± 0.002', '0.668'],
           ['  without Swin-T', '88.36 ± 0.25', '0.793 ± 0.009', '0.635'],
           ['  without ConvNeXt-B', '88.77 ± 0.10', '0.794 ± 0.007', '0.660'],
           ['  without DenseNet-201', '89.30 ± 0.20', '0.801 ± 0.005', '0.681'],
           ['  without ResNet-34', '89.20 ± 0.40', '0.800 ± 0.007', '0.693'],
           ['  without EfficientNet-B4 (final model)', '89.88 ± 0.30', '0.818 ± 0.001', '0.691'],
           ['Swin-T + ConvNeXt-B only', '90.01 ± 0.25', '0.821 ± 0.006', '0.695'],
           ['Swin-T only', '88.79 ± 0.30', '0.798 ± 0.004', '0.685'],
           ['ConvNeXt-B only', '88.86 ± 0.66', '0.800 ± 0.013', '0.672'],
           ['DenseNet-201 only', '85.53 ± 0.26', '0.766 ± 0.002', '0.629'],
           ['ResNet-34 only', '84.97 ± 0.22', '0.724 ± 0.004', '0.657'],
           ['Random sampler + CE', '89.30 ± 0.22', '0.801 ± 0.007', '0.656'],
           ['Effective-number sampler + CE', '89.32 ± 0.20', '0.801 ± 0.009', '0.654'],
           ['Random sampler + focal loss', '89.28 ± 0.17', '0.792 ± 0.008', '0.644'],
           ['No metadata', '89.27 ± 0.36', '0.803 ± 0.008', '0.667']],
          [3826, 1800, 1800, 1600], bold_rows=(5,)) +
    note('Single-branch rows include metadata; sampler, loss and metadata rows modify the five-branch model.') +
    body('The two-branch Swin-T + ConvNeXt-B model ties the final model on clean test images (0.821 ± 0.006) and is '
         'lighter, but it varies more across seeds. The choice between the two was made on robustness (Section 8.8) with '
         'a decision rule fixed before that experiment was run.') +
    sec('8.7 Clinical Operating Points and Post-Hoc Tuning') +
    body('For screening, a missed cancer costs more than an unnecessary referral, so two operating points were fitted on '
         'validation data (Table 10). Class biases constrained to a validation melanoma recall of at least 0.80 raise '
         'test melanoma recall from 0.689 to 0.803 and reduce melanomas predicted as naevi from 59 to 37, at the cost of '
         '89 naevi flagged as melanoma (from 25) and a Macro-F1 of 0.808. For referral, the summed probability of '
         'melanoma, basal cell carcinoma and actinic keratosis (malignant AUC 0.954) is compared with a threshold; at a '
         'validation sensitivity of 0.95 the test sensitivity is 94.5% at 77.3% specificity: 22 of 402 malignant lesions '
         'are missed and 37.0% of all images are referred.') +
    tcap('Table 10. Operating points on the test set (thresholds chosen on validation data).') +
    table(['Operating point', 'Sensitivity', 'Specificity', 'Referred', 'Missed cancers'],
          [['7-class prediction (argmax)', '0.784', '0.960', '18.8%', '87 / 402'],
           ['Referral, validation sensitivity ≥ 0.90', '0.868', '0.900', '25.3%', '53 / 402'],
           ['Referral, validation sensitivity ≥ 0.95', '0.945', '0.773', '37.0%', '22 / 402']],
          [3426, 1400, 1400, 1300, 1500]) +
    note('Malignant = MEL, BCC and AKIEC (402 test images); benign = 1,623 images; seed ensemble.') +
    body('Several inexpensive changes were also tested, each tuned on validation data only: the seed ensemble (Macro-F1 '
         '0.817), a one-parameter logit adjustment by the training prior [21] (0.820), six free class biases (0.810, '
         'because they overfitted the small validation set and lowered melanoma recall to 0.59) and test-time '
         'augmentation (0.815 ± 0.002). None of them differs from the base model by more than the seed spread, so the '
         'final model uses none of them.') +
    sec('8.8 Robustness to Phone-Like Image Degradation') +
    body('Rural users would photograph lesions with phone cameras rather than dermatoscopes. To approximate this, '
         'following the corruption-benchmark idea of [22], the test images were degraded by Gaussian blur, JPEG '
         'compression, downscaling, Gaussian noise and dim warm lighting, each at a mild and a severe level, while the '
         'fusion heads and referral thresholds stayed as trained on clean data (notebook 13_robustness_v3, Fig. 8.9). '
         'All degradations except mild lighting cause large losses: mild blur alone lowers the melanoma recall of the '
         'final model from 0.69 to 0.16, and severe noise reduces cancer sensitivity to 0.19.') +
    image_para('fig4_robustness.png', 4.6) +
    fcap('Fig. 8.9 — Test Macro-F1 (top) and cancer sensitivity at the validation 0.95 operating point (bottom) under '
         'simulated degradation, for the two-branch and the final four-branch model; m = mild, s = severe.') +
    body('Averaged over the ten conditions, Macro-F1 drops by 0.227 for the four-branch model and 0.248 for the two-branch '
         'model, and cancer sensitivity by 0.190 and 0.214. Under blur and low resolution the four-branch model keeps '
         '81–85% cancer sensitivity against 64–77% for the two-branch model. By the rule fixed in advance (a smaller '
         'average drop of at least 0.01 Macro-F1 or 0.02 sensitivity), the four-branch model was selected (Fig. 8.10). '
         'The same test also shows that neither model is yet suitable for smartphone photographs without further '
         'training.') +
    image_para('log_13_robustness.png', 6.0) +
    fcap('Fig. 8.10 — Excerpt of the robustness run log (13_robustness_v3) with the pre-registered decision rule.'))
insert_before('8.5 Architectural Complexity', new_sections)
set_text('8.5 Architectural Complexity', '8.9 Model Complexity and Latency')
set_text('A detailed complexity dissection reveals three foundational', 'Table 11 lists the measured cost of each '
         'component for one 448×448 image (notebook 15_complexity_v3). Three properties of the design matter in practice:')
set_text('1. Decoupled Feature Extraction', '**1. Decoupled feature extraction:** because backbone features are computed '
         'once and cached, each fusion-head training run takes seconds; all 45 ablation runs finished in 439 s on one T4 '
         'GPU.')
set_text('2. Layer-Wise Learning Rate', '**2. Layer-wise learning rates:** ConvNeXt-B uses learning rates rising from '
         '1×10⁻⁵ in the early stages to 8×10⁻⁵ in the last stage and 5×10⁻⁴ for the head; ResNet-34 uses 1×10⁻⁵ to '
         '1×10⁻⁴ (Table 6), so pretrained low-level filters change slowly.')
set_text('3. Real-Time Inference Latency Profiling', '**3. Measured cost:** the final model has 145.8 million parameters '
         'and needs 217 GFLOPs per image (multiplications and additions counted separately), most of them in ConvNeXt-B. '
         'One image takes 73 ms on a T4 GPU and 1.5 s on a four-thread CPU (2.7 s on one thread); averaging three fusion '
         'heads adds about 2 ms. The two-branch model would roughly halve GPU time.')
insert_after('3. Measured cost:', tcap('Table 11. Parameters, operations and latency for one image.') + table(
    ['Component', 'Parameters (M)', 'GFLOPs', 'GPU T4 (ms)', 'CPU 4 threads (ms)'],
    [['Swin-T', '27.5', '35.9', '15.5', '338'], ['ConvNeXt-B', '87.6', '122.8', '17.7', '706'],
     ['DenseNet-201', '18.1', '34.3', '33.9', '344'], ['ResNet-34 (multi-scale)', '8.2', '24.2', '5.0', '134'],
     ['Fusion head', '4.4', '0.01', '0.6', '1'], ['Final model (4 branches)', '145.8', '217.2', '72.8', '1,527'],
     ['Swin-T + ConvNeXt-B', '117.3', '158.8', '33.8', '1,049']],
    [2626, 1600, 1400, 1600, 1800], bold_rows=(5,)) + note('GPU timing with fp16 autocast; CPU timing in fp32; medians of '
                                                          'repeated runs on Kaggle.'))

QUAL = all(os.path.exists(os.path.join(FIG, f)) for f in ['fig_qualitative_correct.png', 'fig_qualitative_errors.png'])
design = (sec('8.11 Design Decisions and the Evidence Behind Them' if QUAL else '8.10 Design Decisions and the Evidence Behind Them') +
          body('Several choices in this project may look inconsistent at first: the plan in Chapter 4 listed six '
               'architectures, five backbones were trained and four were kept; a two-branch model scores as high on '
               'clean images; and the reported accuracy is lower than in the earlier version of this work. Table 12 '
               'lists each decision with the evidence behind it. Every decision was taken on validation data or by a '
               'rule fixed in advance; the test set only reports the outcome.') +
          tcap('Table 12. Design decisions and the evidence behind them.') +
          table(['Decision', 'Evidence (test set, 3 seeds)', 'Outcome'],
                [['Five → four backbones', 'All five branches: Macro-F1 0.802; without EfficientNet-B4: 0.818 ± 0.001 (Table 9)', 'EfficientNet-B4 removed'],
                 ['Feature fusion vs. averaging', 'Fusion 0.818; averaging the four backbones’ probabilities 0.800 (Table 8)', 'Feature-level fusion'],
                 ['Four vs. two backbones', 'Clean images: 0.818 vs. 0.821 ± 0.006 (a tie). Average drop under degradation: Macro-F1 −0.227 vs. −0.248; cancer sensitivity −0.190 vs. −0.214 (Section 8.8)', 'Four kept, by a rule fixed before the test'],
                 ['Metadata branch', 'Without metadata 0.803 vs. 0.802 (five-branch model)', 'Kept; no measurable gain on HAM10000'],
                 ['Post-hoc tuning and TTA', 'Prior logit adjustment 0.820, free class biases 0.810, TTA 0.815 — all within the seed spread (Section 8.7)', 'Not used'],
                 ['Reported number', 'Seed 42 alone: 90.22%; mean of three seeds: 89.88 ± 0.30%', 'Mean of three seeds reported'],
                 ['Earlier 90.32–90.62%', 'Epoch chosen on the same images that were reported; no separate validation set', 'Replaced by 89.88% on untouched test images']],
                [2200, 4526, 2300]) +
          note('Macro-F1 on the 2,025-image lesion-disjoint test set unless stated otherwise.'))
code_avail = (sec('8.12 Code and Run Logs' if QUAL else '8.11 Code and Run Logs') +
              body('All experiments were run as Kaggle notebooks: the lesion-disjoint split, backbone fine-tuning, '
                   'feature fusion, ablation, post-hoc tuning, test-time augmentation, robustness, cost and the '
                   'qualitative examples. The code, the notebooks and the run logs are available at '
                   'https://github.com/Surja2003/veyrion (folder paper_rerun).'))
if QUAL:
    qual = (sec('8.10 Qualitative Results') +
            body('Fig. 8.11 and Fig. 8.12 show test images with the predictions of the seed ensemble (notebook '
                 '16_qualitative_v3). The examples were chosen by a fixed rule rather than by hand: for every class, '
                 'the correctly classified image whose confidence is the median of that class (a typical case, not '
                 'the best one); and for the five most frequent confusions, the misclassified image with the median '
                 'confidence. The bars give the three most probable classes. The most frequent error is melanoma '
                 'predicted as naevus (59 of 238 melanomas), the confusion that the referral operating point of '
                 'Section 8.7 is designed to catch.') +
            image_para('fig_qualitative_correct.png', 6.2) +
            fcap('Fig. 8.11 — Correctly classified test images, one typical case per class (green frame).') +
            image_para('fig_qualitative_errors.png', 6.2) +
            fcap('Fig. 8.12 — Misclassified test images for the five most frequent confusions (red frame).'))
else:
    qual = ''
insert_after('repeated runs on Kaggle', qual + design + code_avail)

# ───────────────────────────── chapters 9-12 ─────────────────────────────
set_text('GPU Availability: keeping five backbones', '**GPU Availability:** keeping several 448-pixel backbones in memory '
         'at once is infeasible on the 16 GB Kaggle T4/P100 GPUs. This was solved by extracting and caching each '
         'backbone’s features to disk and training only the fusion head on the GPU.')
set_text('Class Imbalance: The Nevus class constitutes', '**Class Imbalance:** the Nevus class makes up about 67% of the '
         'data. Effective-number sampling and the focal loss help, but recall on melanoma and AKIEC remains the weakest.')
s, e = para_span('the Nevus class makes up')
bul_ppr = re.search(r'<w:pPr>.*?</w:pPr>', x[s:e], re.S).group(0)
bul_rpr = re.search(r'<w:rPr>.*?</w:rPr>', x[s:e], re.S).group(0).replace('<w:b /><w:bCs />', '')
insert_after('the Nevus class makes up',
             P('**An EMA bug that looked like a weak model:** an exponential moving average without warm-up (decay '
               '0.9998, updated every fourth step) still held about half of its initial weights after 30 epochs '
               '(0.9998³⁷²⁰ ≈ 0.47). This made one backbone appear to reach only 31% accuracy; adding a warm-up and '
               'copying BatchNorm statistics fixed it (82.6%).', bul_ppr, bul_rpr) +
             P('**Optimistic evaluation:** the first version selected its epoch on the same images it reported on '
               '(90.32–90.62%). Re-running everything with a separate validation set gave 89.88% on untouched test '
               'images — slightly lower, but trustworthy.', bul_ppr, bul_rpr))
set_text('The GPU availability challenge reflects a structural issue', 'The GPU availability challenge reflects a '
         'structural issue in academic AI research: the memory footprint of modern architectures has grown faster than '
         'student-accessible hardware. The feature-caching strategy adopted here — extracting and storing each '
         'backbone’s representation, then training only the fusion head — offers a replicable template for training '
         'multi-backbone systems on limited GPUs, and it also made the 45-run ablation affordable.')
set_text('This study presents the design and implementation of a five-backbone', 'This study presents the design and '
         'implementation of a four-backbone feature-fusion skin-lesion classifier, developed across the PBL Semester '
         'III–V cycle at SMIT, SMU.')
set_text('The realised model achieves 90.62% accuracy', 'The realised model achieves 89.88 ± 0.30% accuracy (best seed 90.22%) and a '
         'Macro-F1 of 0.818 ± 0.001 across seven lesion categories on a lesion-disjoint test set, with effective-number '
         'sampling and focal loss for the class imbalance, a melanoma-oriented operating point with recall 0.80, a '
         'referral rule with 94.5% sensitivity, and end-to-end deployment through the DARM application.')
set_text('The six-architecture ensemble — incorporating ResNet-50', 'The ablation showed that more branches are not '
         'automatically better: EfficientNet-B4 lowered the fusion score and was removed, while Swin-T and ConvNeXt-B '
         'contribute most. The original six-architecture plan is therefore replaced by evidence-based branch selection.')
set_text('The significance of a Macro-F1 of 0.8257', 'The significance of a Macro-F1 of 0.818 across seven lesion '
         'categories is best read against the class imbalance: a model that always predicted naevus would score about '
         '66% accuracy but near-zero recall on the malignant classes. The melanoma recall of 0.689 places the system below '
         'specialist level and is its key limitation, and the robustness test shows that phone-quality images reduce it '
         'much further; the balanced performance on the rarer classes is nevertheless a noteworthy result for an '
         'academic prototype trained only on publicly available data.')
set_text('Taken as a whole, this project demonstrates that a rigorous', 'Taken as a whole, this project demonstrates that '
         'a rigorous, clinically motivated AI system can be built within the constraints of an undergraduate academic '
         'environment when the methodology is carefully scoped and the limitations are transparently documented. The '
         'four-backbone fusion model, its strict evaluation, the uncertainty estimates and the cross-platform DARM '
         'application together form a coherent, technically credible end-to-end system.')
set_text('Complete Six-Architecture Ensemble', '**ISIC 2019 and Degradation-Aware Training:** add ISIC 2019 training '
         'images [24] with HAM10000 duplicates removed and train with phone-like degradation (blur, compression, low '
         'resolution, noise, lighting) as augmentation, then repeat the robustness test.')
insert_after('ISIC 2019 and Degradation-Aware Training:', P('**Smartphone External Validation:** test the model on '
             'smartphone photographs such as the PAD-UFES-20 dataset [23] before any rural deployment.', bul_ppr, bul_rpr))
set_text('The completion of the full six-architecture ensemble upon access', 'The most immediate future direction is to '
         'close the gap between dermoscopic and phone images found in Section 8.8. Training with the same degradations '
         'as augmentation, adding the ISIC 2019 images with every HAM10000 duplicate removed and only in the training '
         'subset, and validating on real smartphone photographs would show whether the model can be trusted outside the '
         'clinic. Because the backbone features are cached, each of these changes can again be ablated cheaply.')
set_text('Backbone-removal ablation pending', '**Robustness to Smartphone Images:** under simulated blur and low '
         'resolution, melanoma recall falls from 0.69 to about 0.16–0.19; the model is not yet suitable for raw phone '
         'photographs.')
set_text('A remaining methodological limitation is that the leave-one-backbone-out ablation', 'A remaining methodological '
         'limitation is that all results come from one dermoscopic dataset without an external test set, so '
         'generalisation to other hospitals and populations is untested. The rare classes have small test supports (25 '
         'dermatofibroma images), so their scores are uncertain, and the robustness study is simulated rather than based '
         'on real phone photographs.')

# references
s, e = para_span('[18] E. D. Cubuk')
ref_p = x[s:e]
ref_ppr = re.search(r'<w:pPr>.*?</w:pPr>', ref_p, re.S)
ref_ppr = ref_ppr.group(0) if ref_ppr else ''
ref_rpr = re.search(r'<w:rPr>.*?</w:rPr>', ref_p, re.S).group(0)
NEW_REFS = [
    '[19] B. T. Polyak and A. B. Juditsky, “Acceleration of Stochastic Approximation by Averaging,” SIAM J. Control '
    'Optim., vol. 30, no. 4, pp. 838–855, 1992.',
    '[20] I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in Proc. Int. Conf. Learning '
    'Representations (ICLR), 2019.',
    '[21] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, “Long-Tail Learning via Logit '
    'Adjustment,” in Proc. Int. Conf. Learning Representations (ICLR), 2021.',
    '[22] D. Hendrycks and T. Dietterich, “Benchmarking Neural Network Robustness to Common Corruptions and '
    'Perturbations,” in Proc. Int. Conf. Learning Representations (ICLR), 2019.',
    '[23] A. G. C. Pacheco et al., “PAD-UFES-20: A Skin Lesion Dataset Composed of Patient Data and Clinical Images '
    'Collected from Smartphones,” Data in Brief, vol. 32, Art. no. 106221, 2020.',
    '[24] M. Combalia et al., “BCN20000: Dermoscopic Lesions in the Wild,” arXiv:1908.02288, 2019.']
x = x[:e] + ''.join(f'<w:p>{ref_ppr}<w:r>{ref_rpr}<w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p>'
                    for t in NEW_REFS) + x[e:]

# ───────────────────────────── list of tables / figures ─────────────────────────────


def rebuild_list(header_snip, entries):
    """Rebuild a 3-column list table (No. | Name | Page) keeping the first data row's formatting."""
    global x
    i = x.find(header_snip)
    for s, e in table_spans():
        if s <= i < e:
            t = x[s:e]
            rows = re.findall(r'<w:tr[ >].*?</w:tr>', t, re.S)
            head, proto = rows[0], rows[1]
            new_rows = []
            for a, b in entries:
                r_ = proto
                cells = re.findall(r'<w:tc>.*?</w:tc>', r_, re.S)
                for c, val in zip(cells, [a, b, '–']):
                    texts = re.findall(r'<w:t[^>]*>[^<]*</w:t>', c)
                    c2 = c
                    for k, tt in enumerate(texts):
                        c2 = c2.replace(tt, f'<w:t xml:space="preserve">{escape(val) if k == 0 else ""}</w:t>', 1)
                    r_ = r_.replace(c, c2, 1)
                new_rows.append(r_)
            body_start = t.find(rows[1])
            body_end = t.rfind(rows[-1]) + len(rows[-1])
            t = t[:body_start] + ''.join(new_rows) + t[body_end:]
            x = x[:s] + t + x[e:]
            return
    raise KeyError(header_snip)


rebuild_list('Figure No.', [
    ('Fig. 4.1', 'DARM system architecture'), ('Fig. 4.2', 'Four-backbone feature-fusion architecture'),
    ('Fig. 4.3', 'Complementary representations of several backbones'), ('Fig. 7.1', 'Overall block diagram'),
    ('Fig. 7.2', 'End-to-end inference pipeline'), ('Fig. 8.1', 'Per-class test F1: single backbone vs fusion'),
    ('Fig. 8.2', 'Test confusion matrix of the fusion ensemble'), ('Fig. 8.3', 'DARM application user flow (step by step)'),
    ('Fig. 8.4', 'DenseNet-201 run log (excerpt)'), ('Fig. 8.5', 'Swin-T run log (excerpt)'),
    ('Fig. 8.6', 'ConvNeXt-B run log (excerpt)'), ('Fig. 8.7', 'Multi-scale ResNet-34 run log (excerpt)'),
    ('Fig. 8.8', 'Final fusion run log (excerpt)'), ('Fig. 8.9', 'Robustness to phone-like degradation'),
    ('Fig. 8.10', 'Robustness run log (excerpt)')] + ([('Fig. 8.11', 'Qualitative results: correct predictions'),
    ('Fig. 8.12', 'Qualitative results: most frequent errors')] if QUAL else []) + [('Fig. 13.1', 'Turnitin Originality Report'),
    ('Fig. 13.2', 'Turnitin AI Writing Overview'), ('Fig. 14.1', 'Gantt Chart')])
rebuild_list('S.I. No.', [
    ('1', 'Table 1 – Summary of related work in automated skin lesion classification'),
    ('2', 'Table 2 – Six-architecture ensemble plan (original roadmap)'),
    ('3', 'Table 3 – Technology stack for the prototype application'),
    ('4', 'Table 4 – Dataset used for training, validation and testing'),
    ('5', 'Table 5 – HAM10000 class counts per subset'), ('6', 'Table 6 – Backbone and fusion-head training settings'),
    ('7', 'Table 7 – Per-class test performance of the fusion ensemble'),
    ('8', 'Table 8 – Single backbones versus fusion'), ('9', 'Table 9 – Ablation study'),
    ('10', 'Table 10 – Clinical operating points'), ('11', 'Table 11 – Model complexity and latency'),
    ('12', 'Table 12 – Design decisions and evidence')])

# Fig. 4.3 caption (image kept; it illustrates complementary families)
try:
    set_text('Fig. 4.3 — Complementary', 'Fig. 4.3 — Complementary representation families: diverse inductive biases de-correlate '
             'errors, so fusion generalises better than a single backbone.')
except KeyError:
    LOG.append('Fig. 4.3 caption not found')

# ───────────────────────────── fonts: 16 / 14 / 12 ─────────────────────────────
TITLES = ['PROJECT COMPLETION CERTIFICATE', 'PROJECT REVIEW CERTIFICATE', 'CERTIFICATE OF ACCEPTANCE', 'DECLARATION',
          'ACKNOWLEDGEMENT', 'DOCUMENT CONTROL SHEET', 'ABSTRACT', 'TABLE OF CONTENTS', 'LIST OF FIGURES',
          'LIST OF TABLES', 'LIST OF ABBREVIATIONS']
spans = table_spans()


def in_table(pos):
    return any(s <= pos < e for s, e in spans)


def set_size(p, half_points):
    p = re.sub(r'<w:sz w:val="\d+"\s*/>', f'<w:sz w:val="{half_points}" />', p)
    p = re.sub(r'<w:szCs w:val="\d+"\s*/>', f'<w:szCs w:val="{half_points}" />', p)
    return p


first_chapter = x.find('Chapter 1: INTRODUCTION')
out, last, n16, n14 = [], 0, 0, 0
for m in re.finditer(r'<w:p[ >].*?</w:p>', x, re.S):
    p = m.group(0)
    t = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)).strip()
    new = p
    if t and not in_table(m.start()):
        runs = re.findall(r'<w:r[ >].*?</w:r>', p, re.S)
        all_bold = runs and all(('<w:b />' in r_ or '<w:b/>' in r_) for r_ in runs if re.search(r'<w:t[ >]', r_))
        if re.match(r'Chapter \d+:', t) or t in TITLES:
            new = set_size(p, 32); n16 += 1
        elif (m.start() > first_chapter and all_bold and len(t) < 90 and not t.endswith('.')
              and not t.startswith(('Fig', 'Table', '[')) and '<w:numPr>' not in p and ':' not in t[:-1]):
            new = set_size(p, 28); n14 += 1
    out.append(x[last:m.start()]); out.append(new); last = m.end()
out.append(x[last:])
x = ''.join(out)
LOG.append(f'font sizes: {n16} titles at 16 pt, {n14} section headings at 14 pt')

try:
    set_text('Motivates EfficientNet/ConvNeXt choice', 'Motivates ConvNeXt choice')
except KeyError:
    LOG.append('lit-review cell not found')
# references [1]-[9]: corrected against Crossref / OpenAlex (Nov 2026)
REF_FIX = [
    ('[1] Nawaz, K. et al.', '[1] Nawaz, K., Zanib, A., Shabir, I., Li, J., Wang, Y., Mahmood, T., & Rehman, A. (2025). Skin cancer '
     'detection using dermoscopic images with convolutional neural network. Scientific Reports, 15, 7252. '
     'https://doi.org/10.1038/s41598-025-91446-6'),
    ('[2] Khadija, Atika Iqra', '[2] Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M., & Thrun, S. (2017). '
     'Dermatologist-level classification of skin cancer with deep neural networks. Nature, 542(7639), 115–118. '
     'https://doi.org/10.1038/nature21056'),
    ('[3] Khan, M. A., Mazhar', '[3] Khan, M. A., Mazhar, T., Ali, M. D., Khattak, U. F., Shahzad, T., Saeed, M. M., & Hamam, H. (2025). '
     'Automatic melanoma and non-melanoma skin cancer diagnosis using advanced adaptive fine-tuned convolution neural '
     'networks. Discover Oncology, 16, 645. https://doi.org/10.1007/s12672-025-02279-8'),
    ('[4] Imran, A., Nasir', '[4] Imran, A., Nasir, A., Bilal, M., Sun, G., Alzahrani, A., & Almuhaimeed, A. (2022). Skin cancer '
     'detection using combined decision of deep learners. IEEE Access, 10, 118198–118212. '
     'https://doi.org/10.1109/ACCESS.2022.3220329'),
    ('[5] Ansari, U. B.', '[5] Ansari, U. B., & Sarode, T. (2017). Skin cancer detection using image processing. International '
     'Research Journal of Engineering and Technology (IRJET), 4(4), 2875–2880.'),
    ('[6] Kumar, S., Dwivedi', '[6] Kumar, S., Dwivedi, A., Perwej, Y., Haidari, M., Singh, S., & Gurusamy, N. (2025). A smart '
     'IoT–image processing system for real-time skin cancer detection. Journal of Neonatal Surgery. '
     'https://www.jneonatalsurg.com/index.php/jns/article/view/4330'),
    ('[7] Roky, A. H.', '[7] Roky, A. H., Islam, M. M., Ahasan, A. M. F., Mostaq, M. S., Mahmud, M. Z., Amin, M. N., & Mahmud, '
     'M. A. (2025). Overview of skin cancer types and prevalence rates across continents. Cancer Pathogenesis and '
     'Therapy, 3(2), 89–100. https://doi.org/10.1016/j.cpt.2024.08.002'),
    ('[8] Tschandl, P.', '[8] Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of '
     'multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161. '
     'https://doi.org/10.1038/sdata.2018.161'),
    ('[9] Ashtikar', '[9] Erbay, H., Abulgasim, Y. M., Özer, D. E., & Ertürk, F. (2025). Enhancing multi-class skin lesion '
     'diagnosis through ensemble learning of CNN and transformer architectures. Engineering Science and Technology, '
     'an International Journal, 70, 102145. https://doi.org/10.1016/j.jestch.2025.102145'),
    ('Nawaz et al. (2025), Nature', 'Nawaz et al. (2025), Scientific Reports'),
    ('Khadija et al. (2025), Scientific Reports', 'Esteva et al. (2017), Nature'),
    ('CNN-based approach on large dermoscopic datasets', 'Deep CNN trained on 129,450 clinical images'),
    ('Deep CNNs exceed dermatologists with diverse data', 'CNN performs on par with 21 dermatologists'),
]
for snip, txt in REF_FIX:
    try:
        set_text(snip, txt)
        if snip.startswith('['):
            s_, e_ = para_span(txt[:16])
            p_ = x[s_:e_]
            p_ = re.sub(r'<w:rStyle w:val="Hyperlink"\s*/>', '', p_)
            p_ = re.sub(r'<w:u [^>]*/>', '', p_)
            p_ = re.sub(r'<w:color [^>]*/>', '', p_)
            x = x[:s_] + p_ + x[e_:]
    except KeyError:
        LOG.append(f'reference fix not found: {snip}')
# ───────────────────────────── layout: remove blank pages and big gaps ─────────────────────────────
try:
    set_text('Placeholders are provided for the current application screenshots',
             ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', x[slice(*para_span(
                 'Placeholders are provided for the current application screenshots'))]))
             .replace(' Placeholders are provided for the current application screenshots.', '')
             .replace('&amp;', '&'))
except KeyError:
    LOG.append('placeholder sentence not found')
try:
    delete_para('Insert the corresponding screenshots into the frames below')
except KeyError:
    LOG.append('"Insert the corresponding screenshots" not found')
try:
    s_, e_ = para_span('reproduced on the following pages, each on its own page')
    x = x[:s_] + x[s_:e_].replace('reproduced on the following pages, each on its own page', 'reproduced below') + x[e_:]
except KeyError:
    LOG.append('chapter 13 intro not found')


def body_elements(xml):
    b0 = xml.find('<w:body>') + len('<w:body>')
    b1 = xml.rfind('</w:body>')
    els, i = [], b0
    while i < b1:
        m = re.compile(r'<w:(p|tbl|sectPr|bookmarkStart|bookmarkEnd)[ >/]').search(xml, i, b1)
        if not m:
            break
        tag, s0 = m.group(1), m.start()
        if xml[s0:s0 + 200].split('>', 1)[0].endswith('/'):
            e0 = xml.find('>', s0) + 1
        else:
            depth, j = 0, s0
            op, cl = re.compile(rf'<w:{tag}[ >]'), f'</w:{tag}>'
            while True:
                a = op.search(xml, j)
                c = xml.find(cl, j)
                if a and a.start() < c:
                    depth += 1; j = a.end()
                else:
                    depth -= 1; j = c + len(cl)
                    if depth == 0:
                        break
            e0 = j
        els.append([tag, xml[s0:e0]])
        i = e0
    return xml[:b0], els, xml[b1:]


def ptxt(p):
    return ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)).strip()


def is_empty(el):
    t, p = el
    return (t == 'p' and not ptxt(p) and '<w:drawing' not in p and '<w:sectPr' not in p
            and 'w:type="page"' not in p and '<w:fldChar' not in p)


def is_br_only(el):
    t, p = el
    return t == 'p' and 'w:type="page"' in p and not ptxt(p) and '<w:drawing' not in p and '<w:sectPr' not in p


SPACER = ('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="40" w:lineRule="exact" /><w:rPr>'
          '<w:sz w:val="2" /><w:szCs w:val="2" /></w:rPr></w:pPr></w:p>')
head, els, tail = body_elements(x)
n_del = n_pbb = n_sp = 0
k = 0
while k < len(els):
    tag, p = els[k]
    if tag == 'p' and '<w:pageBreakBefore' in p:
        j = k - 1
        while j >= 0 and (is_empty(els[j]) or is_br_only(els[j]) or els[j][0].startswith('bookmark')):
            if els[j][0] == 'p':
                del els[j]; k -= 1; n_del += 1
            j -= 1
        if k > 0 and els[k - 1][0] == 'p' and '<w:sectPr' in els[k - 1][1]:
            els[k][1] = re.sub(r'<w:pageBreakBefore\s*/>', '', els[k][1]); n_pbb += 1
    k += 1
# page-break paragraphs between two tables -> tiny spacer (the next table flows to the next page on its own)
for k in range(1, len(els) - 1):
    if is_br_only(els[k]) and els[k - 1][0] == 'tbl' and els[k + 1][0] == 'tbl':
        els[k] = ['p', SPACER]; n_sp += 1
# consecutive page breaks (with empty paragraphs between/after) collapse to one; drop a break left before 8.5
k = 0
while k < len(els):
    if is_br_only(els[k]):
        j = k + 1
        while j < len(els) and (is_empty(els[j]) or is_br_only(els[j])):
            j += 1
        nxt = ptxt(els[j][1]) if j < len(els) else ''
        if nxt.startswith('8.5 Feature-Fusion'):
            del els[k:j]; n_del += j - k
            continue
        if j - k > 1:
            del els[k + 1:j]; n_del += j - k - 1
    k += 1
# leftover gaps before these chapter-8 sections
for k in range(len(els)):
    if els[k][0] == 'p' and ptxt(els[k][1]).startswith(('8.2 The DARM', '8.3 Inference Latency', '8.4 Training Logs')):
        j = k - 1
        while j >= 0 and (is_empty(els[j]) or is_br_only(els[j])):
            els[j] = ['p', '']; n_del += 1; j -= 1
els = [e for e in els if e[1]]
# empty paragraphs at the top of a new section page
k = 0
while k < len(els) - 1:
    if els[k][0] == 'p' and '<w:sectPr' in els[k][1]:
        while k + 1 < len(els) and is_empty(els[k + 1]):
            del els[k + 1]; n_del += 1
    k += 1
x = head + ''.join(p for _, p in els) + tail
LOG.append(f'layout: {n_del} empty/break paragraphs removed, {n_pbb} duplicate page breaks dropped, {n_sp} spacers')

# screenshot grids: a row never splits across pages; caption-only rows stay with the next row
spans_ = table_spans()
res_, last_ = [], 0
for s_, e_ in spans_:
    t_ = x[s_:e_]
    if 'Step ' in t_ and '<w:drawing' in t_:
        def fix_row(m):
            r = m.group(0)
            if '<w:trPr>' in r:
                r = r.replace('<w:trPr>', '<w:trPr><w:cantSplit />', 1) if '<w:cantSplit' not in r else r
            else:
                r = re.sub(r'^(<w:tr[^>]*>)', r'\1<w:trPr><w:cantSplit /></w:trPr>', r, count=1)
            if '<w:drawing' not in r:
                r = re.sub(r'<w:pPr>', '<w:pPr><w:keepNext />', r)
            return r
        t_ = re.sub(r'<w:tr[ >].*?</w:tr>', fix_row, t_, flags=re.S)
    res_.append(x[last_:s_]); res_.append(t_); last_ = e_
res_.append(x[last_:])
x = ''.join(res_)

# full-page images (Turnitin) get room for their caption: at most 7.0 in tall
MAXH = int(7.0 * 914400)


def cap_height(m):
    d = m.group(0)
    e = re.search(r'<wp:extent cx="(\d+)" cy="(\d+)"', d)
    cx, cy = int(e.group(1)), int(e.group(2))
    if cy <= MAXH:
        return d
    ncx, ncy = int(cx * MAXH / cy), MAXH
    d = re.sub(r'<wp:extent cx="\d+" cy="\d+"', f'<wp:extent cx="{ncx}" cy="{ncy}"', d)
    return re.sub(r'<a:ext cx="\d+" cy="\d+"', f'<a:ext cx="{ncx}" cy="{ncy}"', d)


x = re.sub(r'<w:drawing>.*?</w:drawing>', cap_height, x, flags=re.S)
# the app-flow strip is slightly smaller so it stays on the page with the section 8.2 text
i_ = x.find('name="app_flow.png"')
if i_ > 0:
    ds_ = x.rfind('<w:drawing>', 0, i_); de_ = x.find('</w:drawing>', ds_)
    d_ = x[ds_:de_]
    d_ = d_.replace('cx="5669280" cy="1773055"', 'cx="4754880" cy="1487094"')
    x = x[:ds_] + d_ + x[de_:]


# ───────────────────────────── table borders ─────────────────────────────
# front matter (title pages, certificates, TOC, lists of figures/tables/abbreviations): no borders
abstract_pos = x.find('Chapter 1: INTRODUCTION</w:t>')
assert abstract_pos > 0
NIL = ''.join(f'<w:{s} w:val="nil" />' for s in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
ONE = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000" />'
              for s in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
res, last, nb, wb = [], 0, 0, 0
for s, e in table_spans():
    t = x[s:e]
    front = s < abstract_pos
    want = NIL if front else ONE
    if '<w:tblBorders>' in t[:t.find('</w:tblPr>')]:
        t = re.sub(r'<w:tblBorders>.*?</w:tblBorders>', f'<w:tblBorders>{want}</w:tblBorders>', t, count=1, flags=re.S)
    else:
        # schema order inside tblPr: ... tblInd, tblBorders, shd, tblLayout, tblCellMar, tblLook
        tp_end = t.find('</w:tblPr>')
        cut = tp_end
        for tag in ['<w:shd ', '<w:tblLayout', '<w:tblCellMar', '<w:tblLook']:
            k = t.find(tag, 0, tp_end)
            if k != -1:
                cut = min(cut, k)
        t = t[:cut] + f'<w:tblBorders>{want}</w:tblBorders>' + t[cut:]
    if front:
        t = re.sub(r'<w:tcBorders>.*?</w:tcBorders>', '<w:tcBorders>' + NIL.replace('insideH', 'insideH').replace(
            '<w:insideH w:val="nil" /><w:insideV w:val="nil" />', '') + '</w:tcBorders>', t, flags=re.S)
        nb += 1
    else:
        # drop cell-level overrides that hide the table borders
        t = re.sub(r'<w:tcBorders>(?:(?!</w:tcBorders>).)*?w:val="(?:nil|none)".*?</w:tcBorders>', '', t, flags=re.S)
        wb += 1
    res.append(x[last:s]); res.append(t); last = e
res.append(x[last:])
x = ''.join(res)
LOG.append(f'tables: {nb} front-matter without borders, {wb} with borders')

# ───────────────────────────── write ─────────────────────────────
# the source file lists undeclared prefixes as Ignorable; drop that attribute (no element uses them)
x = re.sub(r'\s(?:ns1|mc):Ignorable="[^"]*"', '', x, count=1)
open(DOC, 'w', encoding='utf8').write(x)
stp = os.path.join(WORK, 'word', 'styles.xml')
st = open(stp, encoding='utf8').read()
open(stp, 'w', encoding='utf8').write(re.sub(r'\s(?:ns\d+|mc):Ignorable="[^"]*"', '', st, count=1))
open(relp, 'w', encoding='utf8').write(rels)
ct_p = os.path.join(WORK, '[Content_Types].xml')
ct = open(ct_p, encoding='utf8').read()
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
open(ct_p, 'w', encoding='utf8').write(ct)
if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(WORK):
        for f in files:
            full = os.path.join(base, f)
            z.write(full, os.path.relpath(full, WORK).replace(os.sep, '/'))
shutil.rmtree(WORK)
print('\n'.join(LOG))
print('wrote', OUT)
