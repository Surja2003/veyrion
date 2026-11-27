"""Build the conference paper inside the ProComm/IEEE Word template (pbl/Full-Paper-template.docx).

Uses only the template's own styles (papertitle, AuthorData, Abstract, Heading1/2, BodyTextIndent,
Caption, TableHead, Tabletext, BulletList, Heading3 = References Text). All numbers come from the
Kaggle runs logged in this project (01-05 backbones, 01_fusion_v3, 07, 09, 11, 12, 13, 15).
"""
import os, re, shutil, zipfile, sys
from xml.sax.saxutils import escape
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else r'D:\nov2026 laptop\darm\pbl\Full-Paper-template.docx'
OUT_DOCX = os.path.join(HERE, 'Skin_Lesion_Conference_Paper_v3.docx')
WORK = os.path.join(HERE, '_build_paper')
FIG = os.path.join(HERE, 'figures')
QUAL = os.path.exists(os.path.join(FIG, 'fig_qualitative_paper.png'))
ROB_FIG = 5 if QUAL else 4

COL_W = 4680            # one column, twips (template: 9820 text width, 461 gap)
EMU_PER_IN = 914400

# ───────────────────────────── XML helpers ─────────────────────────────


def r(text, b=False, i=False, sup=False, sub=False, sz=None, sc=False):
    props = ''
    if b: props += '<w:b/>'
    if i: props += '<w:i/>'
    if sc: props += '<w:smallCaps/>'
    if sz: props += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if sup: props += '<w:vertAlign w:val="superscript"/>'
    if sub: props += '<w:vertAlign w:val="subscript"/>'
    rpr = f'<w:rPr>{props}</w:rPr>' if props else ''
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def parse_inline(s, sz=None):
    """*italic*, **bold**, ^{sup}, _{sub} -> runs."""
    out = []
    for tok in re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]*\}|_\{[^}]*\})', s):
        if not tok:
            continue
        if tok.startswith('**'):
            out.append(r(tok[2:-2], b=True, sz=sz))
        elif tok.startswith('*'):
            out.append(r(tok[1:-1], i=True, sz=sz))
        elif tok.startswith('^{'):
            out.append(r(tok[2:-1], sup=True, sz=sz))
        elif tok.startswith('_{'):
            out.append(r(tok[2:-1], sub=True, sz=sz))
        else:
            out.append(r(tok, sz=sz))
    return ''.join(out)


def p(style, text='', ppr_extra='', runs=None):
    body = runs if runs is not None else parse_inline(text)
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr_extra}</w:pPr>{body}</w:p>'


def body(text):
    return p('BodyTextIndent', text)


def h1(text):
    return p('Heading1', text)


def h2(text):
    return p('Heading2', text)


def bullet(text):
    return p('BulletList', text)


EQ_N = [0]


def eq(expr):
    EQ_N[0] += 1
    ppr = ('<w:tabs><w:tab w:val="center" w:pos="2340"/><w:tab w:val="right" w:pos="4680"/></w:tabs>'
           '<w:spacing w:before="60" w:after="60"/><w:ind w:firstLine="0"/><w:jc w:val="left"/>')
    runs = '<w:r><w:tab/></w:r>' + parse_inline(expr) + '<w:r><w:tab/></w:r>' + r(f'({EQ_N[0]})')
    return p('BodyTextIndent', ppr_extra=ppr, runs=runs)


def caption(text, keep_next=False):
    extra = '<w:keepNext/>' if keep_next else ''
    return p('Caption', ppr_extra=extra + '<w:jc w:val="center"/>', runs=parse_inline(text))


TBL_N = [0]


def table(title, header, rows, widths, align=None, note=None, sz=16):
    """IEEE-style table: rule above and below, rule under the header row."""
    TBL_N[0] += 1
    assert abs(sum(widths) - COL_W) < 5, (title, sum(widths))
    align = align or (['left'] + ['center'] * (len(header) - 1))
    out = [caption(f'Table {TBL_N[0]}. {title}', keep_next=True)]
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    bd = ('<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
          '<w:left w:val="nil"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
          '<w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>')
    tbl = [f'<w:tbl><w:tblPr><w:tblW w:w="{COL_W}" w:type="dxa"/><w:jc w:val="center"/>{bd}'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="40" w:type="dxa"/>'
           '<w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
           '<w:tblLook w:val="0000"/></w:tblPr>' + f'<w:tblGrid>{grid}</w:tblGrid>']

    def row(cells, head=False, last_head=False):
        tr = ['<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if head else '') + '</w:trPr>']
        for c, w, a in zip(cells, widths, align):
            tcb = ('<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'
                   if last_head else '')
            sty = 'TableHead' if head else 'Tabletext'
            tr.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{tcb}<w:vAlign w:val="center"/></w:tcPr>'
                      f'<w:p><w:pPr><w:pStyle w:val="{sty}"/><w:keepNext/><w:spacing w:before="10" w:after="10"/>'
                      f'<w:jc w:val="{a}"/></w:pPr>{parse_inline(c, sz=sz)}</w:p></w:tc>')
        tr.append('</w:tr>')
        return ''.join(tr)

    tbl.append(row(header, head=True, last_head=True))
    for rw in rows:
        tbl.append(row(rw))
    tbl.append('</w:tbl>')
    out.append(''.join(tbl))
    if note:
        out.append(p('Source', ppr_extra='<w:spacing w:before="20" w:after="120"/><w:jc w:val="both"/>',
                     runs=parse_inline(note, sz=16)))
    else:
        out.append('<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')
    return ''.join(out)


FIGS = []          # (rid, filename)
FIG_N = [0]


def figure(fname, text, width_in=3.2):
    FIG_N[0] += 1
    n = FIG_N[0]
    rid = f'rIdFig{n}'
    FIGS.append((rid, fname))
    wpx, hpx = Image.open(os.path.join(FIG, fname)).size
    cx = int(width_in * EMU_PER_IN); cy = int(cx * hpx / wpx)
    drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
               f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{100 + n}" name="Figure {n}"/>'
               '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
               '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               f'<pic:nvPicPr><pic:cNvPr id="{100 + n}" name="{fname}"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
               '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
               '</wp:inline></w:drawing></w:r>')
    pic = f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120"/><w:jc w:val="center"/></w:pPr>{drawing}</w:p>'
    cap = p('Caption', ppr_extra='<w:jc w:val="both"/>', runs=parse_inline(f'Figure {n}. {text}'))
    return pic + cap


def ref(text):
    return p('Heading3', ppr_extra='<w:spacing w:after="60"/><w:ind w:left="360" w:hanging="360"/>',
             runs=parse_inline(text))


# ───────────────────────────── content ─────────────────────────────
TITLE = ('Multi-Backbone Feature Fusion with Patient Metadata for Seven-Class Skin Lesion '
         'Classification: Held-Out Evaluation, Referral Operating Points, and Robustness')
AUTHORS = 'Nespendra Das, Vibhanshu Vaibhav, Shaharul Alam Barlaskar, Om Prakash Singh'
AFFIL = 'Department of Artificial Intelligence and Data Science, Sikkim Manipal Institute of Technology'
PLACE = 'Majhitar, Sikkim, India'

ABSTRACT = (
    'Abstract - Automated analysis of dermoscopic images can support skin cancer screening where '
    'dermatologists are scarce, but results reported on HAM10000 are often inflated when images of one '
    'lesion fall on both sides of a split or when models are selected on the data used to report them. '
    'This work fuses four fine-tuned backbones (Swin-T, ConvNeXt-B, DenseNet-201 and a multi-scale '
    'ResNet-34) with patient metadata at the feature level, trains the fusion head with effective-number '
    'sampling and a focal loss, and evaluates it under a strict protocol: lesion-disjoint training, '
    'validation and test subsets, every model and threshold choice made on validation data only, one '
    'evaluation on a 2,025-image test set, and three random seeds. The fused model reaches 89.88 ± 0.30% '
    'accuracy (90.22% for the best of three seeds) and a macro-F1 of 0.818 ± 0.001, against 0.803 for the best single backbone and 0.800 for '
    'probability averaging. Ablations show that Swin-T and ConvNeXt-B contribute most and that '
    'every single backbone alone is clearly weaker than the fusion. A validation-tuned operating point raises '
    'melanoma recall from 0.69 to 0.80, and a malignant-versus-benign referral rule reaches 94.5% '
    'sensitivity at 77.3% specificity. A degradation study shows that blur and low resolution sharply '
    'reduce melanoma recall, a limitation for smartphone use that is reported explicitly.')
INDEX = ('Index Terms - Class imbalance, dermoscopy, feature fusion, model robustness, skin lesion '
         'classification')

S = []   # body blocks (two-column part)
S.append(p('Abstract', ABSTRACT))
S.append('<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr></w:p>')
S.append(p('Abstract', INDEX))

# I. Introduction
S.append(h1('I. Introduction'))
S.append(body(
    'Skin cancer is among the most common cancers, and melanoma in particular can spread quickly, so '
    'early assessment matters. In rural areas, where a dermatologist may not be available, an automated '
    'tool that flags suspicious lesions for referral could shorten the path to care. Deep networks trained '
    'on dermoscopic images are the usual basis for such tools, and HAM10000 [1] is the most widely used '
    'public benchmark for seven-class classification.'))
S.append(body(
    'Three properties of this benchmark make honest evaluation harder than it looks. First, the data are '
    'strongly imbalanced: melanocytic nevi make up about two thirds of the images, so overall accuracy '
    'can stay high while rare and clinically important classes are learned poorly. Second, many lesions '
    'are photographed more than once; if images of the same lesion are split between training and test '
    'data, the test set partly measures recognition of images already seen. Third, when the same images '
    'are used both to choose a model and to report its score, the reported score is optimistic. Our own '
    'earlier pipeline had this last weakness, and this paper replaces it.'))
S.append(body('The contributions of this work are the following:'))
S.append(bullet('A lesion-disjoint train / validation / test protocol in which every choice, including '
                'checkpoints, branch selection and decision thresholds, is made on validation data, and the '
                'test set is evaluated once, over three random seeds.'))
S.append(bullet('A feature-level fusion of four fine-tuned backbones with patient metadata, compared on the '
                'same test images with each backbone alone, with probability averaging, and with ablations '
                'of every branch, the sampler, the loss and the metadata.'))
S.append(bullet('Clinically oriented operating points for melanoma recall and for malignant-versus-benign '
                'referral, an analysis of robustness to phone-like image degradation, and the model cost.'))

# II. Related work
S.append(h1('II. Related Work'))
S.append(body(
    'Convolutional networks are the standard approach to dermoscopic classification. Nawaz et al. [2] '
    'combined augmentation and class weighting to counter imbalance, and Khan et al. [3] used adaptively '
    'fine-tuned CNNs to separate melanoma from non-melanoma cancers; both report that minority classes '
    'remain the limiting factor. Several studies combine models: Imran et al. [4] fused the decisions of '
    'several deep learners, and Erbay et al. [5] ensembled CNN and transformer architectures on HAM10000. '
    'These are decision-level ensembles, whereas feature-level fusion concatenates intermediate '
    'representations so that one trainable head can learn interactions between them; this work uses the '
    'latter and compares it directly with probability averaging.'))
S.append(body(
    'Patient data can complement image features: Pacheco and Krohling [6] reported gains from clinical '
    'information in skin cancer detection, although the benefit depends on the data and encoding. For '
    'imbalance, focal loss [7] down-weights well-classified examples and class-balanced weighting [8] '
    'rescales each class by its effective number of samples. Both are used here, and both are ablated.'))

# III. Data and protocol
S.append(h1('III. Data and Evaluation Protocol'))
S.append(h2('A. Dataset'))
S.append(body(
    'HAM10000 [1] contains 10,015 dermoscopic images in seven classes: melanocytic nevi (NV), melanoma (MEL), '
    'benign keratosis-like lesions (BKL), basal cell carcinoma (BCC), actinic keratoses and intraepithelial '
    'carcinoma (AKIEC), vascular lesions (VASC) and dermatofibroma (DF). Each image has the patient\u2019s age '
    'and sex, the lesion localization and a lesion identifier. Not every label is histopathologically '
    'confirmed; some come from follow-up, expert consensus or confocal microscopy [1].'))
S.append(h2('B. Lesion-Disjoint Split'))
S.append(body(
    'The data were first divided with StratifiedGroupKFold (lesion identifier as group, class as '
    'stratum, seed 42) into a development set of 7,990 images and a test set of 2,025 images. The '
    'development set was then divided in the same way, with six folds, into 6,651 training and 1,339 '
    'validation images; folds with fewer than ten DF images in validation were rejected so that every '
    'class could be scored during model selection. No lesion appears in more than one subset, which the '
    'pipeline asserts in code. Table 1 lists the class counts. The test set is touched only once per '
    'trained model, after every choice has been fixed.'))
S.append(table('HAM10000 class counts per subset',
               ['Class', 'All images', 'Train + val', 'Test'],
               [['NV', '6,705', '5,373', '1,332'], ['MEL', '1,113', '875', '238'],
                ['BKL', '1,099', '869', '230'], ['BCC', '514', '404', '110'],
                ['AKIEC', '327', '273', '54'], ['VASC', '142', '106', '36'],
                ['DF', '115', '90', '25'], ['**Total**', '**10,015**', '**7,990**', '**2,025**']],
               [1200, 1160, 1160, 1160],
               note='Train + val is divided into 6,651 training and 1,339 validation images, lesion-disjoint.'))
S.append(h2('C. Preprocessing'))
S.append(body(
    'Images are resized to 448 × 448 pixels and normalized per channel with the ImageNet mean *\u03bc* and '
    'standard deviation *\u03c3*, as in (1). Age is standardized; sex and localization are categorical.'))
S.append(eq('*x*\u2032 = (*x* \u2212 *\u03bc*) / *\u03c3*'))

# IV. Method
S.append(h1('IV. Method'))
S.append(body(
    'The pipeline has two stages (Figure 1). Each backbone is first fine-tuned on its own as a seven-class '
    'classifier. Its best checkpoint is then frozen, and features for all three subsets are extracted '
    'once with the deterministic evaluation transform and stored together with an image-identifier '
    'manifest, so that row order can be verified before fusion. A small fusion network is trained on the '
    'cached features.'))
S.append(figure('fig1_architecture.png',
                'Proposed pipeline. Four backbones are fine-tuned separately, frozen and used as feature '
                'extractors; their features and a metadata embedding are normalized, concatenated and '
                'classified by an MLP head. The final prediction averages three heads trained with '
                'different seeds.'))
S.append(h2('A. Backbone Fine-Tuning'))
S.append(body(
    'The four backbones span different inductive biases: Swin-T [9] (shifted-window attention), '
    'ConvNeXt-B [10] (a modernized CNN), DenseNet-201 [11] (dense connectivity) and a multi-scale '
    'ResNet-34 [12] whose layer1, layer2 and layer3 outputs are pooled and concatenated (64 + 128 + 256 = '
    '448 dimensions). '
    'Table 2 lists the settings. Swin-T, ConvNeXt-B and ResNet-34 are fully fine-tuned with RandAugment '
    '(two operations, magnitude 9), flips, random erasing and label smoothing; DenseNet-201 '
    'fine-tunes its last blocks with BatchNorm frozen, geometric and colour augmentation '
    'and effective-number sampling. All use AdamW [15], a two-epoch linear warm-up followed by cosine '
    'decay, a batch of 64 (16 × 4 accumulation) and mixed precision on one T4 GPU.'))
S.append(table('Backbone and fusion-head training settings',
               ['Model', 'LR (trunk / head)', 'WD', 'Ep.', 'Sampling, loss'],
               [['Swin-T', '5e-5 / 5e-4', '1e-3', '20', 'shuffle; CE, LS'],
                ['ConvNeXt-B', '1e-5\u21928e-5 / 5e-4', '1e-3', '20', 'shuffle; CE, LS'],
                ['DenseNet-201', '1e-4 / 1e-3', '1e-4', '30', 'eff.-number, CE'],
                ['ResNet-34 MS', '1e-5\u21921e-4 / 5e-4', '1e-3', '20', 'shuffle; CE, LS'],
                ['EffNet-B4', '1e-4 / 1e-3', '1e-4', '30', 'eff.-number, CE'],
                ['Fusion head', '1e-3', '1e-4', '\u226460', 'eff.-number, focal']],
               [1080, 1420, 440, 340, 1400], align=['left', 'center', 'center', 'center', 'left'],
               note='LR ranges are layer-wise; LS = label smoothing 0.1; all models use AdamW and EMA weights.'))
S.append(body(
    'An exponential moving average (EMA) of the weights [14] is kept for every model, with the warm-up '
    'in (2) and (3), where *t* counts optimizer updates; BatchNorm running statistics are copied rather '
    'than averaged. The checkpoint with the best validation macro-F1 of the EMA weights is kept.'))
S.append(eq('*\u03b8\u0304*_{t} = *d*_{t}*\u03b8\u0304*_{t\u22121} + (1 \u2212 *d*_{t})*\u03b8*_{t}'))
S.append(eq('*d*_{t} = min(0.999, (1 + *t*)/(10 + *t*))'))
S.append(h2('B. Metadata Branch and Fusion Head'))
S.append(body(
    'Localization and sex are mapped to learned embeddings of 16 and 8 dimensions, concatenated with '
    'standardized age (25 inputs) and passed through a fully connected layer, GELU and layer '
    'normalization to a 128-dimensional vector. Each image feature is layer-normalized; the ResNet-34 '
    'feature is first projected to 128 dimensions (linear, tanh, dropout 0.3). The fused vector has the '
    'size given in (4).'))
S.append(eq('*d* = 768 + 1,024 + 1,920 + 128 + 128 = 3,968'))
S.append(body(
    'The head is an MLP 3,968 \u2192 1,024 \u2192 256 \u2192 7 with layer normalization, GELU and dropout of 0.4 '
    'and 0.3. It is trained with AdamW (learning rate 10^{\u22123}, weight decay 10^{\u22124}), cosine decay, '
    'batches of 128, at most 60 epochs and early stopping with a patience of 15 on validation macro-F1, '
    'with EMA as in (2) and (3). Imbalance is handled by sampling: class *c* with *n*_{c} training images '
    'is drawn with probability proportional to *w*_{c} in (5), with *\u03b2* = 0.9999 [8]. The loss is the '
    'standard multiclass focal loss [7] in (6), where *p*_{t} is the predicted probability of the true class and '
    '*\u03b3* = 2.'))
S.append(eq('*w*_{c} = (1 \u2212 *\u03b2*) / (1 \u2212 *\u03b2*^{n}_{c})'))
S.append(eq('*L* = \u2212(1 \u2212 *p*_{t})^{\u03b3} log *p*_{t}'))
S.append(body(
    'Three heads are trained with seeds 42, 43 and 44. Results are reported as mean \u00b1 standard deviation '
    'over seeds; per-class results use the seed ensemble, the average of the three heads\u2019 probabilities, '
    'which is also the deployed model. The ensemble is not chosen on test data.'))
S.append(h2('C. Metrics'))
S.append(body(
    'Because of the imbalance, the main metric is macro-F1 in (7), the unweighted mean of the per-class '
    'F1-scores over *K* = 7 classes; accuracy, support-weighted F1, balanced accuracy (mean recall), melanoma '
    'recall and macro one-vs-rest AUC are also given. For referral, MEL, BCC and AKIEC are treated as '
    'malignant, and sensitivity and specificity are computed on the summed malignant probability.'))
S.append(eq('Macro-F1 = (1/*K*) \u2211_{c} 2*P*_{c}*R*_{c} / (*P*_{c} + *R*_{c})'))

# V. Results
S.append(h1('V. Results'))
S.append(h2('A. Single Backbones Versus Fusion'))
S.append(body(
    'Table 3 compares, on the same 2,025 test images, each backbone alone, plain averaging of the four '
    'backbones\u2019 probabilities, and the feature-level fusion. The fused model reaches 89.88 \u00b1 0.30% '
    'accuracy and a macro-F1 of 0.818 \u00b1 0.001, ahead of the best single backbone (ConvNeXt-B, 0.803) and '
    'of probability averaging (0.800). Its macro-F1 varies by only 0.001 across seeds. Validation and test '
    'scores agree closely (validation macro-F1 0.826 for the same heads), which suggests that the selection '
    'procedure did not overfit the validation set.'))
S.append(table('Test results on 2,025 held-out images',
               ['Model', 'Acc. (%)', 'Macro-F1', 'W-F1', 'MEL rec.', 'AUC'],
               [['DenseNet-201', '85.33', '0.762', '0.853', '0.643', '0.959'],
                ['ResNet-34 MS', '85.73', '0.648', '0.850', '0.622', '0.956'],
                ['Swin-T', '88.44', '0.795', '0.882', '0.672', '0.963'],
                ['ConvNeXt-B', '88.40', '0.803', '0.881', '0.630', '0.979'],
                ['Prob. averaging', '88.79', '0.800', '0.885', '0.647', '0.982'],
                ['**Fusion (mean)**', '**89.88 \u00b1 0.30**', '**0.818 \u00b1 0.001**', '**0.897**', '**0.691**', '**0.977**'],
                ['Fusion (ens.)', '89.88', '0.817', '0.896', '0.689', '0.979']],
               [1160, 940, 1000, 520, 540, 520],
               note='Prob. averaging = mean of the four backbones’ probabilities; mean = 3 seeds ± SD, ens. = seed ensemble; single backbones use seed 42; W-F1 = support-weighted F1; AUC = macro one-vs-rest.'))
S.append(h2('B. Per-Class Behaviour'))
S.append(body(
    'Table 4 and Figure 2 give the per-class results of the ensemble. NV is recognized most reliably '
    '(F1 0.954). BCC, VASC, DF and BKL reach F1-scores between 0.82 and 0.88, while MEL (0.729) and AKIEC '
    '(0.654) remain the weakest. The dominant error is melanoma predicted as nevus (59 of 238 melanomas), '
    'the clinically most serious confusion. Figure 3 shows that fusion gains most over ConvNeXt-B on '
    'MEL (+0.07 F1) and BKL (+0.04), and loses on AKIEC.'))
S.append(table('Per-class test results of the seed ensemble',
               ['Class', 'Precision', 'Recall', 'F1', 'Support'],
               [['NV', '0.936', '0.972', '0.954', '1,332'], ['MEL', '0.774', '0.689', '0.729', '238'],
                ['BKL', '0.877', '0.804', '0.839', '230'], ['BCC', '0.785', '0.864', '0.823', '110'],
                ['AKIEC', '0.702', '0.611', '0.654', '54'], ['VASC', '0.967', '0.806', '0.879', '36'],
                ['DF', '0.950', '0.760', '0.844', '25'],
                ['Macro avg.', '0.856', '0.787', '0.817', '2,025']],
               [1080, 900, 900, 900, 900]))
S.append(figure('fig2_confusion_matrix.png',
                'Test confusion matrix of the seed ensemble. Numbers are counts; colour is the recall of each '
                'true class. The largest off-diagonal entry is MEL predicted as NV.', width_in=3.0))
S.append(figure('fig3_per_class_f1.png',
                'Per-class test F1 of the best single backbone (ConvNeXt-B) and of the fused ensemble.'))
if QUAL:
    S.append(h2('C. Qualitative Examples'))
if QUAL:
  S.append(body(
    'Figure 4 shows test images with the predictions of the seed ensemble. The examples were chosen by a '
    'fixed rule rather than by hand: for the three cancer classes (MEL, BCC, AKIEC), the correctly '
    'classified image whose confidence is the median of that class; and for the three most frequent '
    'confusions, the misclassified image with the median confidence. The most frequent error is melanoma '
    'predicted as naevus (59 of 238 melanomas), the confusion that the referral rule of Section V-F is '
    'designed to catch.'))
if QUAL:
    S.append(figure('fig_qualitative_paper.png',
                    'Test images with predictions of the seed ensemble (T = true class, P = predicted class '
                    'and probability, 2nd = second most probable class). Top: correct cancer cases (green). '
                    'Bottom: the three most frequent confusions (red).', width_in=3.25))
S.append(h2('D. Ablation Study'))
S.append(body(
    'Table 5 removes one component at a time (three seeds each). Starting from five branches, removing '
    'Swin-T or ConvNeXt-B costs about 0.01 macro-F1, removing DenseNet-201 or ResNet-34 costs about 0.002, '
    'and removing EfficientNet-B4 [13] improves macro-F1 by 0.016 with a smaller spread. EfficientNet-B4 was '
    'therefore dropped, giving the four-branch model used everywhere else. Every image branch alone, even '
    'with metadata, is clearly worse than fusion. The effective-number sampler and the focal loss matter '
    'mainly in combination: replacing either by the plain alternative changes macro-F1 by 0.001 to 0.011. '
    'Removing metadata leaves macro-F1 unchanged (0.803 versus 0.802), so on HAM10000 the metadata branch '
    'adds little beyond the images.'))
S.append(table('Ablations on the test set (mean \u00b1 SD over 3 seeds)',
               ['Configuration', 'Acc. (%)', 'Macro-F1', 'MEL rec.'],
               [['All 5 branches', '89.45 \u00b1 0.10', '0.802 \u00b1 0.002', '0.668'],
                ['  \u2212 Swin-T', '88.36 \u00b1 0.25', '0.793 \u00b1 0.009', '0.635'],
                ['  \u2212 ConvNeXt-B', '88.77 \u00b1 0.10', '0.794 \u00b1 0.007', '0.660'],
                ['  \u2212 DenseNet-201', '89.30 \u00b1 0.20', '0.801 \u00b1 0.005', '0.681'],
                ['  \u2212 ResNet-34 MS', '89.20 \u00b1 0.40', '0.800 \u00b1 0.007', '0.693'],
                ['  **\u2212 EfficientNet-B4 (final)**', '**89.88 \u00b1 0.30**', '**0.818 \u00b1 0.001**', '**0.691**'],
                ['Swin-T + ConvNeXt-B', '90.01 \u00b1 0.25', '0.821 \u00b1 0.006', '0.695'],
                ['Swin-T only', '88.79 \u00b1 0.30', '0.798 \u00b1 0.004', '0.685'],
                ['ConvNeXt-B only', '88.86 \u00b1 0.66', '0.800 \u00b1 0.013', '0.672'],
                ['DenseNet-201 only', '85.53 \u00b1 0.26', '0.766 \u00b1 0.002', '0.629'],
                ['ResNet-34 MS only', '84.97 \u00b1 0.22', '0.724 \u00b1 0.004', '0.657'],
                ['Random sampler + CE', '89.30 \u00b1 0.22', '0.801 \u00b1 0.007', '0.656'],
                ['Eff.-number + CE', '89.32 \u00b1 0.20', '0.801 \u00b1 0.009', '0.654'],
                ['Random sampler + focal', '89.28 \u00b1 0.17', '0.792 \u00b1 0.008', '0.644'],
                ['No metadata', '89.27 \u00b1 0.36', '0.803 \u00b1 0.008', '0.667']],
               [1980, 1000, 1000, 700],
               note='Single-branch rows include metadata. Sampler, loss and metadata rows modify the five-branch model.'))
S.append(body(
    'The two-branch Swin-T + ConvNeXt-B model ties the final model on clean test images (0.821 \u00b1 0.006) '
    'and is lighter, but it varies more across seeds. The choice between them was made on robustness '
    '(Section V-G) with a decision rule fixed before that experiment was run.'))
S.append(h2('E. Post-Hoc Calibration and Test-Time Augmentation'))
S.append(body(
    'Several inexpensive changes were tested, each tuned on validation data only. The seed ensemble gave '
    '0.817 macro-F1; a one-parameter logit adjustment by the training prior [16] gave 0.820; six free '
    'class biases fitted on validation gave 0.810, because they overfitted the small validation set and '
    'lowered melanoma recall to 0.59. Test-time augmentation over flips and rotations, with the view set '
    'chosen per backbone on validation, gave 0.815 \u00b1 0.002. None of these differs from the base model '
    'by more than the seed spread, so the final model uses none of them.'))
S.append(h2('F. Clinical Operating Points'))
S.append(body(
    'For screening, a missed cancer costs more than an unnecessary referral. Two operating points were '
    'therefore fitted on validation data (Table 6). Class biases constrained to a validation melanoma '
    'recall of at least 0.80 raise test melanoma recall from 0.689 to 0.803 and reduce melanomas predicted '
    'as nevi from 59 to 37, at the cost of 89 nevi flagged as melanoma (from 25) and a macro-F1 of 0.808. '
    'For referral, thresholding the summed probability of MEL, BCC and AKIEC (malignant AUC 0.954) at a '
    'validation sensitivity of 0.95 yields 94.5% test sensitivity and 77.3% specificity: 22 of 402 '
    'malignant lesions are missed and 37.0% of all images are referred.'))
S.append(table('Operating points on the test set (thresholds from validation)',
               ['Operating point', 'Sens.', 'Spec.', 'Referred', 'Missed'],
               [['7-class argmax', '0.784', '0.960', '18.8%', '87'],
                ['Referral, val sens. \u2265 0.90', '0.868', '0.900', '25.3%', '53'],
                ['Referral, val sens. \u2265 0.95', '0.945', '0.773', '37.0%', '22']],
               [1880, 650, 650, 800, 700],
               note='Malignant = MEL, BCC, AKIEC (402 test images); benign = 1,623 images. Seed ensemble.'))
S.append(h2('G. Robustness to Phone-Like Degradation'))
S.append(body(
    'Rural users would photograph lesions with phone cameras rather than dermatoscopes. To approximate '
    'this, following the corruption benchmark idea of [17], the test images were degraded by Gaussian '
    'blur, JPEG compression, downscaling, Gaussian noise and dim warm lighting, each at a mild and a '
    f'severe level, while the heads and thresholds stayed as trained on clean data (Figure {ROB_FIG}). All '
    'degradations except mild lighting cause large losses. Mild blur alone lowers melanoma recall of the '
    'final model from 0.69 to 0.16, and severe noise reduces malignant sensitivity to 0.19. Averaged over '
    'the ten conditions, macro-F1 drops by 0.227 for the four-branch model and 0.248 for the two-branch '
    'model, and malignant sensitivity by 0.190 and 0.214. Under blur and low resolution, the four-branch '
    'model keeps 81\u201385% malignant sensitivity against 64\u201377% for the two-branch model. By the rule '
    'fixed in advance (a smaller average drop of at least 0.01 macro-F1 or 0.02 sensitivity), the '
    'four-branch model was selected.'))
S.append(figure('fig4_robustness.png',
                'Test macro-F1 (top) and malignant sensitivity at the validation 0.95 operating point (bottom) '
                'under simulated degradation; m = mild, s = severe. Heads and thresholds are those trained '
                'on clean data.'))
S.append(h2('H. Model Cost'))
S.append(body(
    'Table 7 lists the cost for one 448 \u00d7 448 image. The final model has 145.8 million parameters and '
    'requires 217 GFLOPs (multiplications and additions counted separately), most of them in ConvNeXt-B. '
    'Inference takes 73 ms on a T4 GPU and 1.5 s on a four-thread CPU; averaging three heads adds about '
    '2 ms. The two-branch model would halve GPU time.'))
S.append(table('Parameters, operations and latency (batch of one)',
               ['Component', 'Params (M)', 'GFLOPs', 'GPU (ms)', 'CPU-4 (ms)'],
               [['Swin-T', '27.5', '35.9', '15.5', '338'], ['ConvNeXt-B', '87.6', '122.8', '17.7', '706'],
                ['DenseNet-201', '18.1', '34.3', '33.9', '344'], ['ResNet-34 MS', '8.2', '24.2', '5.0', '134'],
                ['Fusion head', '4.4', '0.01', '0.6', '1'],
                ['**Final (4 branches)**', '**145.8**', '**217.2**', '**72.8**', '**1,527**'],
                ['Swin-T + ConvNeXt-B', '117.3', '158.8', '33.8', '1,049']],
               [1700, 760, 720, 740, 760],
               note='Kaggle T4 GPU with fp16 autocast; CPU with four threads in fp32; medians of repeated runs.'))

# VI. Discussion
S.append(h1('VI. Discussion'))
S.append(body(
    'The final model is more reliable than our earlier version rather than more accurate on paper. The '
    'earlier pipeline reported 90.32% accuracy on images that were also used to select its epoch, whereas '
    'the present 89.88% is measured on images that played no role in any decision. Three practical lessons '
    'emerged. First, an EMA without warm-up (decay 0.9998, updated every fourth step) still held about '
    'half of its initial weights after 30 epochs (0.9998^{3720} \u2248 0.47); this reduced an earlier '
    'backbone run to 31% accuracy, and the warm-up and BatchNorm copy in (2) and (3) raised it to 82.6%. '
    'Second, components that seem helpful in isolation can hurt in combination, as EfficientNet-B4 did '
    'here, which is why every branch was ablated on held-out data. Third, post-hoc tuning on a small '
    'validation set can easily overfit, as the free class biases showed.'))
S.append(body(
    'Several design choices may look inconsistent at first: the project started from a six-architecture '
    'plan, trained five backbones and kept four; a two-branch model scores as high on clean images; and '
    'the reported accuracy is lower than in our earlier version. Table 8 lists each decision with the '
    'evidence behind it. Every decision was taken on validation data or by a rule fixed in advance, and '
    'the test set only reports the outcome.'))
S.append(table('Design decisions and the evidence behind them',
               ['Decision', 'Evidence (test, 3 seeds)', 'Outcome'],
               [['5 → 4 backbones', 'All five: macro-F1 0.802; without EfficientNet-B4: 0.818 ± 0.001', 'EfficientNet-B4 removed'],
                ['Feature fusion vs. averaging', 'Fusion 0.818; averaging the four backbones’ probabilities 0.800', 'Feature-level fusion'],
                ['4 vs. 2 backbones', 'Clean: 0.818 vs. 0.821 ± 0.006 (tie). Mean drop under degradation: macro-F1 −0.227 vs. −0.248, sensitivity −0.190 vs. −0.214', '4 kept (rule fixed in advance)'],
                ['Metadata branch', 'Without metadata 0.803 vs. 0.802 (five-branch model)', 'Kept; no gain on HAM10000'],
                ['Post-hoc tuning, TTA', 'Prior logit adjustment 0.820, free class biases 0.810, TTA 0.815; all within the seed spread', 'Not used'],
                ['Reported figure', 'Seed 42 alone: 90.22%; mean of 3 seeds: 89.88 ± 0.30%', 'Mean reported'],
                ['Earlier 90.32%', 'Epoch chosen on the reporting images; no separate validation set', 'Replaced by 89.88%']],
               [1150, 2350, 1180],
               note='Macro-F1 on the 2,025-image lesion-disjoint test set; degradation results from Section V-G.'))
S.append(body(
    'The study has clear limits. It uses one dermoscopic dataset and no external test set, so generalization '
    'to other hospitals and populations is untested. Rare classes have small test supports (25 DF images), '
    'so their scores are uncertain. The degradation study is simulated and does not replace photographs '
    'taken with real phones, and it shows that the model is not yet suitable for smartphone images. The '
    'model is a research prototype and has not been clinically validated.'))

# VII. Conclusion
S.append(h1('VII. Conclusion and Future Work'))
S.append(body(
    'A four-branch feature-fusion model with patient metadata reached 89.88 ± 0.30% accuracy (best seed 90.22%) and 0.818 macro-F1 '
    'on a lesion-disjoint test set under a protocol in which no decision used test data, outperforming '
    'every single backbone and probability averaging. Validation-tuned operating points raise melanoma '
    'recall to 0.80 and give a referral rule with 94.5% sensitivity, but sensitivity collapses under blur '
    'and low resolution. Future work will add training data from ISIC 2019 [19] with HAM10000 duplicates '
    'removed and only in the training subset, train with phone-like degradation as augmentation, test on '
    'smartphone images such as PAD-UFES-20 [18], and evaluate a lighter model on the device itself.'))
S.append(h1('Reproducibility'))
S.append(body(
    'All experiments were run as Kaggle notebooks (split, backbone fine-tuning, fusion, ablation, tuning, '
    'test-time augmentation, robustness, cost and qualitative examples). The code, notebooks and run logs '
    'are available at https://github.com/Surja2003/veyrion (folder paper_rerun).'))
S.append(h1('Acknowledgements'))
S.append(body(
    'The authors thank Dr. Swarup Sarkar for supervising the project. '
    'The authors used an AI assistant for code debugging and editing support. All experiments were '
    'designed, run and checked by the authors, who take responsibility for the content.'))

# References (numbered in order of first citation)
S.append(h1('References'))
REFS = [
    '[1] P. Tschandl, C. Rosendahl, and H. Kittler, \u201cThe HAM10000 dataset, a large collection of multi-source '
    'dermatoscopic images of common pigmented skin lesions,\u201d *Sci. Data*, vol. 5, Art. no. 180161, 2018.',
    '[2] K. Nawaz, A. Zanib, I. Shabir, J. Li, Y. Wang, T. Mahmood, and A. Rehman, \u201cSkin cancer detection using '
    'dermoscopic images with convolutional neural network,\u201d *Sci. Rep.*, vol. 15, Art. no. 7252, 2025.',
    '[3] M. A. Khan, T. Mazhar, M. D. Ali, U. F. Khattak, T. Shahzad, M. M. Saeed, and H. Hamam, \u201cAutomatic '
    'melanoma and non-melanoma skin cancer diagnosis using advanced adaptive fine-tuned convolution neural '
    'networks,\u201d *Discover Oncol.*, vol. 16, Art. no. 645, 2025.',
    '[4] A. Imran, A. Nasir, M. Bilal, G. Sun, A. Alzahrani, and A. Almuhaimeed, \u201cSkin cancer detection using '
    'combined decision of deep learners,\u201d *IEEE Access*, vol. 10, pp. 118198\u2013118212, 2022.',
    '[5] H. Erbay, Y. M. Abulgasim, D. E. \u00d6zer, and F. Ert\u00fcrk, \u201cEnhancing multi-class skin lesion diagnosis '
    'through ensemble learning of CNN and transformer architectures,\u201d *Eng. Sci. Technol., Int. J.*, vol. 70, '
    'Art. no. 102145, 2025.',
    '[6] A. G. C. Pacheco and R. A. Krohling, \u201cThe impact of patient clinical information on automated skin '
    'cancer detection,\u201d *Comput. Biol. Med.*, vol. 116, Art. no. 103545, 2020.',
    '[7] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Doll\u00e1r, \u201cFocal loss for dense object detection,\u201d in '
    '*Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980\u20132988.',
    '[8] Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie, \u201cClass-balanced loss based on effective number of '
    'samples,\u201d in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 9268\u20139277.',
    '[9] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo, \u201cSwin Transformer: Hierarchical '
    'vision transformer using shifted windows,\u201d in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, '
    'pp. 9992\u201310002.',
    '[10] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, \u201cA ConvNet for the 2020s,\u201d in '
    '*Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 11976\u201311986.',
    '[11] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, \u201cDensely connected convolutional '
    'networks,\u201d in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 4700\u20134708.',
    '[12] K. He, X. Zhang, S. Ren, and J. Sun, \u201cDeep residual learning for image recognition,\u201d in *Proc. IEEE '
    'Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770\u2013778.',
    '[13] M. Tan and Q. V. Le, \u201cEfficientNet: Rethinking model scaling for convolutional neural networks,\u201d in '
    '*Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105\u20136114.',
    '[14] B. T. Polyak and A. B. Juditsky, \u201cAcceleration of stochastic approximation by averaging,\u201d *SIAM J. '
    'Control Optim.*, vol. 30, no. 4, pp. 838\u2013855, 1992.',
    '[15] I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d in *Proc. Int. Conf. Learn. '
    'Represent. (ICLR)*, 2019.',
    '[16] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, \u201cLong-tail learning via logit '
    'adjustment,\u201d in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.',
    '[17] D. Hendrycks and T. Dietterich, \u201cBenchmarking neural network robustness to common corruptions and '
    'perturbations,\u201d in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.',
    '[18] A. G. C. Pacheco *et al.*, \u201cPAD-UFES-20: A skin lesion dataset composed of patient data and clinical '
    'images collected from smartphones,\u201d *Data Brief*, vol. 32, Art. no. 106221, 2020.',
    '[19] M. Combalia *et al.*, \u201cBCN20000: Dermoscopic lesions in the wild,\u201d arXiv:1908.02288, 2019.',
]
for t in REFS:
    S.append(ref(t))

S.append(h1('About the Authors'))
S.append(body('**Nespendra Das** is an undergraduate student in the Department of Artificial Intelligence '
              'and Data Science at Sikkim Manipal Institute of Technology, Majhitar, Sikkim, India.'))
S.append(body('**Vibhanshu Vaibhav** is an undergraduate student in the Department of Artificial Intelligence '
              'and Data Science at Sikkim Manipal Institute of Technology, Majhitar, Sikkim, India.'))
S.append(body('**Shaharul Alam Barlaskar** is a faculty member in the Department of Artificial Intelligence and '
              'Data Science at Sikkim Manipal Institute of Technology, Majhitar, Sikkim, India.'))
S.append(body('**Om Prakash Singh** is the Head of the Department of Artificial Intelligence and Data Science '
              'at Sikkim Manipal Institute of Technology, Majhitar, Sikkim, India.'))

# ───────────────────────────── assemble ─────────────────────────────
PG = ('<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1210" w:bottom="1440" '
      'w:left="1210" w:header="720" w:footer="720" w:gutter="0"/>')
head = (p('papertitle', runs=r(TITLE)) +
        p('AuthorData', ppr_extra='<w:spacing w:after="0"/>', runs=r(AUTHORS)) +
        p('AuthorData', ppr_extra='<w:spacing w:after="0"/>', runs=r(AFFIL, i=True)) +
        p('AuthorData', ppr_extra='<w:spacing w:after="120"/>', runs=r(PLACE, i=True)) +
        f'<w:p><w:pPr><w:sectPr>{PG}<w:cols w:space="720"/></w:sectPr></w:pPr></w:p>')
balance = f'<w:p><w:pPr><w:sectPr><w:type w:val="continuous"/>{PG}<w:cols w:num="2" w:space="461"/></w:sectPr></w:pPr></w:p>'
final_sect = f'<w:sectPr><w:type w:val="continuous"/>{PG}<w:cols w:space="720"/></w:sectPr>'

if os.path.exists(WORK):
    shutil.rmtree(WORK)
with zipfile.ZipFile(TEMPLATE) as z:
    z.extractall(WORK)
docp = os.path.join(WORK, 'word', 'document.xml')
x = open(docp, encoding='utf8').read()
root_open = x[:x.index('<w:body>') + len('<w:body>')]
xml = root_open + head + ''.join(S) + balance + final_sect + '</w:body></w:document>'
open(docp, 'w', encoding='utf8').write(xml)

# images + relationships; drop comments, footer and template images
relp = os.path.join(WORK, 'word', '_rels', 'document.xml.rels')
rels = open(relp, encoding='utf8').read()
for rid in ['rId8', 'rId9', 'rId10', 'rId11', 'rId12', 'rId13', 'rId14']:
    rels = re.sub(rf'<Relationship Id="{rid}"[^>]*/>', '', rels)
os.makedirs(os.path.join(WORK, 'word', 'media'), exist_ok=True)
for f in os.listdir(os.path.join(WORK, 'word', 'media')):
    os.remove(os.path.join(WORK, 'word', 'media', f))
new = ''
for rid, fname in FIGS:
    shutil.copy(os.path.join(FIG, fname), os.path.join(WORK, 'word', 'media', fname))
    new += (f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            f'relationships/image" Target="media/{fname}"/>')
rels = rels.replace('</Relationships>', new + '</Relationships>')
open(relp, 'w', encoding='utf8').write(rels)
for f in ['comments.xml', 'commentsExtended.xml', 'commentsIds.xml', 'footer1.xml']:
    fp = os.path.join(WORK, 'word', f)
    if os.path.exists(fp):
        os.remove(fp)
ctp = os.path.join(WORK, '[Content_Types].xml')
ct = open(ctp, encoding='utf8').read()
ct = re.sub(r'<Override PartName="/word/(comments|commentsExtended|commentsIds|footer1)\.xml"[^>]*/>', '', ct)
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
open(ctp, 'w', encoding='utf8').write(ct)
# core properties: title, no template author
cp = os.path.join(WORK, 'docProps', 'core.xml')
c = open(cp, encoding='utf8').read()
c = re.sub(r'<dc:title>.*?</dc:title>|<dc:title/>', f'<dc:title>{escape(TITLE)}</dc:title>', c)
c = re.sub(r'<dc:creator>.*?</dc:creator>', f'<dc:creator>{escape(AUTHORS)}</dc:creator>', c)
c = re.sub(r'<cp:lastModifiedBy>.*?</cp:lastModifiedBy>', f'<cp:lastModifiedBy>{escape(AUTHORS)}</cp:lastModifiedBy>', c)
open(cp, 'w', encoding='utf8').write(c)

if os.path.exists(OUT_DOCX):
    os.remove(OUT_DOCX)
with zipfile.ZipFile(OUT_DOCX, 'w', zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(WORK):
        for f in files:
            full = os.path.join(base, f)
            z.write(full, os.path.relpath(full, WORK).replace(os.sep, '/'))
shutil.rmtree(WORK)
print('wrote', OUT_DOCX, '| tables', TBL_N[0], '| figures', FIG_N[0], '| equations', EQ_N[0])
