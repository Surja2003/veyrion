"""Write page numbers (from Word, via find_pages.ps1 -> _pages.tsv) into the report's TOC, LoF and LoT tables."""
import os, re, shutil, zipfile, sys
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
DOCX = os.path.join(HERE, 'PBL_REPORT_2026_sem5_FINAL_v3.docx')
pages = {}
for line in open(os.path.join(HERE, '_pages.tsv'), encoding='utf-8-sig'):
    if '\t' in line:
        k, v = line.rstrip('\n').split('\t')
        pages[k.strip()] = v.strip()

TOC = {'Abstract': 'ABSTRACT', 'List of Figures': 'LIST OF FIGURES', 'List of Tables': 'LIST OF TABLES',
       'List of Abbreviations': 'LIST OF ABBREVIATIONS', 'Introduction': 'Chapter 1: INTRODUCTION',
       'Literature Review': 'Chapter 2: LITERATURE REVIEW', 'Problem Definition': 'Chapter 3: PROBLEM DEFINITION',
       'Four-Backbone Feature-Fusion System': 'Chapter 4: FOUR-BACKBONE FEATURE-FUSION SYSTEM',
       'Solution Strategy': 'Chapter 5: SOLUTION STRATEGY', 'Tech Stack': 'Chapter 6: TECH STACK',
       'Methodology': 'Chapter 7: METHODOLOGY', 'Result / Output of the Project': 'Chapter 8: RESULT / OUTPUT OF THE PROJECT',
       'Challenges Faced': 'Chapter 9: CHALLENGES FACED', 'Conclusion': 'Chapter 10: CONCLUSION',
       'Future Scope': 'Chapter 11: FUTURE SCOPE', 'Limitations': 'Chapter 12: LIMITATIONS',
       'Plagiarism & AI-Writing Report': 'Chapter 13: PLAGIARISM', 'Gantt Chart': 'Chapter 14: GANTT CHART',
       'References': 'Chapter 15: REFERENCES'}
LOT_KEYS = {'1': 'Table 1. Summary', '2': 'Table 2. Six-architecture', '3': 'Table 3. Technology', '4': 'Table 4. Dataset used',
            '5': 'Table 5. HAM10000', '6': 'Table 6. Backbone', '7': 'Table 7. Per-class', '8': 'Table 8. Single',
            '9': 'Table 9. Ablations', '10': 'Table 10. Operating', '11': 'Table 11. Parameters', '12': 'Table 12. Design'}

work = os.path.join(HERE, '_fill')
if os.path.exists(work):
    shutil.rmtree(work)
with zipfile.ZipFile(DOCX) as z:
    z.extractall(work)
dp = os.path.join(work, 'word', 'document.xml')
x = open(dp, encoding='utf8').read()


def cells(row):
    return re.findall(r'<w:tc>.*?</w:tc>', row, re.S)


def text(c):
    return ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', c)).replace('&amp;', '&').strip()


def set_cell(c, val):
    ts = re.findall(r'<w:t[^>]*>[^<]*</w:t>', c)
    if not ts:
        return c
    c2 = c.replace(ts[0], f'<w:t xml:space="preserve">{escape(val)}</w:t>', 1)
    for t in ts[1:]:
        c2 = c2.replace(t, '<w:t xml:space="preserve"></w:t>', 1)
    return c2


n = 0
for t_m in re.finditer(r'<w:tbl>.*?</w:tbl>', x, re.S):
    pass
rows = re.findall(r'<w:tr[ >].*?</w:tr>', x, re.S)
for row in rows:
    cs = cells(row)
    if len(cs) != 3:
        continue
    a, b, c = text(cs[0]), text(cs[1]), text(cs[2])
    page = None
    if b in TOC:
        page = pages.get(TOC[b])
    elif a.startswith('Fig. ') and len(a) < 12:
        key = a + (' —' if a != 'Fig. 14.1' else '')
        page = pages.get(key)
    elif b.startswith('Table ') and a in LOT_KEYS:
        page = pages.get(LOT_KEYS[a])
    if page:
        new = row.replace(cs[2], set_cell(cs[2], page), 1)
        x = x.replace(row, new, 1)
        n += 1
open(dp, 'w', encoding='utf8').write(x)
os.remove(DOCX)
with zipfile.ZipFile(DOCX, 'w', zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(work):
        for f in files:
            full = os.path.join(base, f)
            z.write(full, os.path.relpath(full, work).replace(os.sep, '/'))
shutil.rmtree(work)
print('page numbers written:', n)
