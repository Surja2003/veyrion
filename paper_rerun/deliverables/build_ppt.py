"""Update the PBL presentation to the final four-backbone results (input: _deck_b.pptx with two copies of slide 14)."""
import copy, os, re
from pptx import Presentation
from pptx.util import Emu
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
import subprocess, sys
ADD_SLIDE = os.environ.get('ADD_SLIDE', r'C:/Users/dasne/AppData/Local/Claude-Data/claude_pzs8sxrjxfjjc/local-agent-mode-sessions/'
                           r'skills-plugin/b761f4eb-0e9a-401f-92bd-d1d4a8b9ebc2/d9268d9b-0ac3-486a-8c6b-1afe7ee2330a/'
                           r'skills/pptx/scripts/add_slide.py')
QUAL = all(os.path.exists(os.path.join(FIG, f)) for f in ['fig_qualitative_correct.png', 'fig_qualitative_errors.png'])
E = 1 + int(QUAL)                      # extra figure slides after slide 16: design decisions (+ qualitative)
import zipfile


def slide_file(deck, n):
    """File name (slideK.xml) of the n-th slide in presentation order."""
    z = zipfile.ZipFile(deck)
    pres = z.read('ppt/presentation.xml').decode('utf8')
    rels = z.read('ppt/_rels/presentation.xml.rels').decode('utf8')
    tgt = {}
    for rel in re.findall(r'<Relationship [^>]*/>', rels):
        i_, t_ = re.search(r'Id="([^"]+)"', rel), re.search(r'Target="slides/(slide\d+\.xml)"', rel)
        if i_ and t_:
            tgt[i_.group(1)] = t_.group(1)
    return [tgt[r] for r in re.findall(r'<p:sldId [^>]*r:id="([^"]+)"', pres)][n - 1]


src = os.path.join(HERE, '_deck_b.pptx')
for k in range(E):
    out_k = os.path.join(HERE, f'_deck_c{k + 1}.pptx')
    subprocess.run([sys.executable, ADD_SLIDE, src, slide_file(src, 16), '--after', slide_file(src, 16 + k),
                    '-o', out_k], check=True, stdout=subprocess.DEVNULL)
    src = out_k
p = Presentation(src)
S = list(p.slides)
LOG = []


def paras(slide):
    for sh in slide.shapes:
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                yield para
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        yield para


def sub(slide_no, old, new):
    """Replace text inside a paragraph (runs merged into the first run, formatting of that run kept)."""
    for para in paras(S[slide_no - 1]):
        runs = para.runs
        full = ''.join(r.text for r in runs)
        if old in full:
            runs[0].text = full.replace(old, new)
            for r in runs[1:]:
                r.text = ''
            return
    LOG.append(f'NOT FOUND on slide {slide_no}: {old[:50]}')


def set_picture(slide_no, fname):
    s = S[slide_no - 1]
    pics = [sh for sh in s.shapes if sh.shape_type == 13]
    pic = max(pics, key=lambda sh: sh.width * sh.height)
    box_l, box_t, box_w, box_h = pic.left, pic.top, pic.width, pic.height
    _, rid = s.part.get_or_add_image_part(os.path.join(FIG, fname))
    pic._element.blipFill.blip.rEmbed = rid
    w, h = Image.open(os.path.join(FIG, fname)).size
    scale = min(box_w / w, box_h / h)
    pic.width, pic.height = int(w * scale), int(h * scale)
    pic.left = box_l + (box_w - pic.width) // 2
    pic.top = box_t + (box_h - pic.height) // 2


def caption(slide_no, lines):
    s = S[slide_no - 1]
    box = [sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith('Fig-')][0]
    ps = box.text_frame.paragraphs
    for k, para in enumerate(ps):
        txt = lines[k] if k < len(lines) else ''
        if para.runs:
            para.runs[0].text = txt
            for r in para.runs[1:]:
                r.text = ''


def page_box(slide):
    for sh in slide.shapes:
        if sh.has_text_frame and re.fullmatch(r'\s*\d+\s*', sh.text_frame.text) and 'type="slidenum"' not in sh._element.xml:
            return sh
    return None


# ── text updates ──
sub(2, 'Model Working (Five-Backbone)', 'Model Working (Four-Backbone)')
sub(6, 'Directly validates our five-backbone', 'Directly validates our multi-backbone')
sub(9, 'lesion-grouped split', 'lesion-disjoint train / val / test split')
sub(9, 'fuse 5 backbones; cache features, train only the head.',
    'fuse 4 backbones; cache features, train only the head.')
sub(11, 'five-backbone fusion', 'four-backbone fusion')
sub(11, 'Backbones: Swin [6], ConvNeXt [7], EfficientNet [8], DenseNet [9], ResNet [10]; dataset HAM10000 [5].',
    'Backbones: Swin [6], ConvNeXt [7], DenseNet [9], ResNet [10]; dataset HAM10000 [5].')
sub(12, '7 classes; lesion-grouped split.', '7 classes; lesion-disjoint split: 6,651 train / 1,339 val / 2,025 test.')
sub(13, 'five-backbone fusion reaches 90.62% accuracy, Macro-F1 0.8257 on HAM10000 [5].',
    'four-backbone fusion reaches 89.9% accuracy (best seed 90.2%) and Macro-F1 0.818 on an untouched, lesion-disjoint test set [5].')
sub(17 + E, 'Five 448-px backbones [6][7][8][9][10] are too heavy for a phone; inference runs on a server.',
    'Four 448-px backbones [6][7][9][10] (145.8 M parameters) are too heavy for a phone; inference runs on a server.')
sub(17 + E, 'Dermoscopic training vs. real smartphone photos leaves a domain gap.',
    'Dermoscopic training vs. phone photos: simulated mild blur drops melanoma recall from 0.69 to 0.16.')
sub(18 + E, 'fuse five backbones [6][7][8][9][10] + metadata [13] so their errors de-correlate.',
    'fuse four backbones [6][7][9][10] + metadata [13]; a branch is kept only if the ablation shows it helps.')
sub(18 + E, 'Memory: cache backbone features and train only the compact fusion head.',
    'Memory: cache backbone features and train only the compact fusion head (45 ablation runs in 7 min).')
sub(20 + E, 'lesion-grouped split + augmentation.', 'lesion-disjoint train / val / test split + augmentation.')
sub(20 + E, 'Fine-tune 5 backbones; cache features.', 'Fine-tune 5 backbones (4 kept); cache features.')
sub(20 + E, 'Image vs image+metadata; validate.', '45-run ablation, operating points, robustness test.')

# ── figure slides 14 (model), 15 (results), 16 (ablation + robustness) ──
set_picture(11, 'system_architecture_v3.png')
set_picture(14, 'slide_architecture.png')
caption(14, ['Fig-2 : Model Working — Four-Backbone Feature Fusion (3,968-D → 7 classes)',
             'Backbones [6][7][9][10]; focal loss [11]; Effective-Number sampling [12]; metadata [13].'])
set_picture(15, 'slide_results.png')
caption(15, ['Fig-3 : Results on the held-out, lesion-disjoint test set (2,025 images, 3 seeds)',
             'Every choice made on validation data; the test set was used once. Fusion beats every single backbone.'])
set_picture(16, 'slide_ablation_robustness.png')
set_picture(17, 'slide_design_decisions.png')
caption(17, ['Fig-5 : Design decisions and the evidence behind them',
             'Every decision was taken on validation data or by a rule fixed in advance; the test set only reports the outcome.'])
if QUAL:
    from PIL import Image as _I
    a_, b_ = (_I.open(os.path.join(FIG, f)).convert('RGB') for f in ['fig_qualitative_correct.png', 'fig_qualitative_errors.png'])
    w_ = max(a_.width, b_.width)
    both = _I.new('RGB', (w_, a_.height + b_.height + 20), 'white')
    both.paste(a_, ((w_ - a_.width) // 2, 0)); both.paste(b_, ((w_ - b_.width) // 2, a_.height + 20))
    both.save(os.path.join(FIG, 'slide_qualitative.png'))
    set_picture(18, 'slide_qualitative.png')
    caption(18, ['Fig-6 : Model output on test images (top: correct, one per class; bottom: most frequent errors)',
                 'Examples chosen by a fixed rule (median confidence), not by hand; bars = top-3 probabilities.'])
caption(16, ['Fig-4 : Single branch vs fusion, and robustness to phone-like image degradation',
             'Every single backbone is weaker than the fusion. Under mild blur melanoma recall falls from 0.69 to 0.16; 4 backbones hold up better than 2.'])

# ── manual page numbers: 14 -> 12, new 15 -> 13, 16 -> 14, later slides +2 ──
for idx, num in [(15, 13), (16, 14)] + [(16 + j, 14 + j) for j in range(1, E + 1)]:
    b = page_box(S[idx - 1])
    if b:
        r = b.text_frame.paragraphs[0].runs[0]
        r.text = re.sub(r'\d+', str(num), r.text)
for idx in range(17 + E, len(S) + 1):
    b = page_box(S[idx - 1])
    if b:
        for para in b.text_frame.paragraphs:
            for r in para.runs:
                if r.text.strip().isdigit():
                    r.text = r.text.replace(r.text.strip(), str(int(r.text.strip()) + 2 + E))

# ── contents table: add the two new slides, renumber, new page numbers ──
tbl_shape = [sh for sh in S[1].shapes if sh.has_table][0]
tbl = tbl_shape.table
rows = list(tbl._tbl.tr_lst)
mw = [r for r in rows if 'Model Working' in ''.join(t.text or '' for t in r.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t'))][0]
new = copy.deepcopy(mw)
mw.addnext(new)
NS = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
pages = {'Introduction': '1', 'Literature Survey': '2-5', 'Summary of Literature Survey': '6',
         'Problem Definition + Solution Strategies': '7', 'Objectives': '8', 'System Architecture': '9',
         'Materialistic Findings': '10', 'Feasibility & Viability': '11', 'Model Working (Four-Backbone)': '12',
         'Results, Ablation & Robustness': f'13-{14 + E}', 'Challenges and Bottlenecks': str(15 + E),
         'Strategies to Overcome These Challenges': str(16 + E), 'Impact and Benefits': str(17 + E),
         'Action Plan': str(18 + E), 'Gantt Chart': str(19 + E), 'References': str(20 + E)}


def set_cell(tc, text):
    ts = list(tc.iter(NS + 't'))
    if ts:
        ts[0].text = text
        for t in ts[1:]:
            t.text = ''


cells = list(new.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}tc'))
set_cell(cells[1], 'Results, Ablation & Robustness')
k = 0
for r in tbl._tbl.tr_lst[1:]:
    cs = list(r.iter(NS + 'tc'))
    name = ''.join(t.text or '' for t in cs[1].iter(NS + 't')).strip()
    k += 1
    set_cell(cs[0], f'{k}.')
    if name in pages:
        set_cell(cs[2], pages[name])
    else:
        LOG.append(f'TOC row without page: {name}')
# keep the table the same height
n = len(tbl._tbl.tr_lst)
h = int(tbl_shape.height / n)
for r in tbl._tbl.tr_lst:
    r.set('h', str(h))
    for tc in r.iter(NS + 'tc'):
        tcPr = tc.find(NS + 'tcPr')
        if tcPr is not None:
            tcPr.set('marT', '18000'); tcPr.set('marB', '18000')
        for rpr in tc.iter(NS + 'rPr'):
            if rpr.get('sz') and int(rpr.get('sz')) > 1300:
                rpr.set('sz', '1300')

# ── code link on the references slide (copy of the last reference paragraph) ──
for sh in S[len(S) - 1].shapes:
    if sh.has_text_frame and '[13] Pacheco' in sh.text_frame.text:
        last = [pp for pp in sh.text_frame.paragraphs if pp.text.strip()][-1]
        new_p = copy.deepcopy(last._p)
        last._p.addnext(new_p)
        from pptx.text.text import _Paragraph
        np_ = _Paragraph(new_p, last._parent)
        np_.runs[0].text = 'Code, Kaggle notebooks and run logs: https://github.com/Surja2003/veyrion (folder paper_rerun)'
        for r in np_.runs[1:]:
            r.text = ''
        np_.runs[0].font.bold = True
        break
else:
    LOG.append('references box not found')

out = os.path.join(HERE, 'PBL_5thSem_Presentation_v3.pptx')
p.save(out)
print('\n'.join(LOG) or 'all edits applied')
print('wrote', out)
