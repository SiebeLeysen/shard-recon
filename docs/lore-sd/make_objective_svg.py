#!/usr/bin/env python3
"""Draws objective.svg for README.md: the objective, why consistent slice positions minimise it, and the block-wise
(alternating) minimisation. No dependencies."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TH, C, WC, OM, INK, SUB, MUT = '#d4552b', '#1a8a66', '#2a6fbf', '#8a8984', '#1d1d1f', '#3a3a3c', '#6e6e73'
W, H = 1000, 700
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
     '''<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker>
<style>.t{font-size:15px;font-weight:700;fill:#1d1d1f}.s{font-size:12px;fill:#3a3a3c}.m{font-size:11px;fill:#6e6e73}
.h{font-size:13px;font-weight:700;fill:#6e6e73;letter-spacing:.08em}.eq{font-size:22px;fill:#1d1d1f;font-family:Georgia,serif}
.lab{font-size:11px;font-weight:700}</style></defs>''', f'<rect width="{W}" height="{H}" fill="#fff"/>']


def sub(t, size=13): return f'<tspan baseline-shift="sub" font-size="{size}">{t}</tspan>'
ITALIC = ' font-style="italic"'
def col(t, c, italic=True): return f'<tspan fill="{c}"{ITALIC if italic else ""}>{t}</tspan>'


# ---- 1. the objective
o.append('<text class="h" x="30" y="32">1 · ONE OBJECTIVE</text>')
eq = ('Σ' + sub('i') + ' ' + col('ω', OM) + sub(col('i', OM)) +
      ' ( <tspan font-style="italic">y</tspan>' + sub('i') + ' − [ P(' + col('θ', TH) + sub(col('g(i)', TH)) + ') · S(' + col('c', C) + ', ' +
      col('w', WC) + ') ]' + sub('i') + ' )²')
o.append(f'<text class="s" x="500" y="52" text-anchor="middle">minimise over ' + col('θ', TH, False) + ', ' + col('c', C, False) + ' and ' + col('w', WC, False) + ' ≥ 0:</text>')
o.append(f'<text class="eq" x="500" y="84" text-anchor="middle">{eq}</text>')
for x, c, lab, txt in [(152, OM, 'ω  slice weight', 'set by the outlier rule'), (330, INK, 'y  measured sample', 'one voxel of one slice'),
                       (512, TH, 'θ  motion of slice group g', '6 rigid parameters per shot'),
                       (720, C, 'c  ODF per voxel', '28 SH coefficients, all shells'), (880, WC, 'w  response weights', '163 atoms per voxel, ≥ 0')]:
    o.append(f'<text class="lab" x="{x}" y="116" text-anchor="middle" fill="{c}">{lab}</text>')
    o.append(f'<text class="m" x="{x}" y="132" text-anchor="middle">{txt}</text>')
o.append('<text class="s" x="500" y="160" text-anchor="middle">Re-cut one motion-free brain S at every slice\'s position θ (operator P) and compare with what the scanner measured.</text>')

# ---- 2. why the right motion minimises it
o.append('<text class="h" x="30" y="206">2 · WHY THE MINIMUM IS AT THE TRUE MOTION</text>')


def stack(x0, y0, shifts, title, note, bad):
    o.append(f'<rect x="{x0}" y="{y0}" width="455" height="196" rx="8" fill="#fafafa" stroke="#d1d1d6"/>')
    o.append(f'<text class="t" x="{x0 + 16}" y="{y0 + 26}">{title}</text>')
    prof = [40, 46, 54, 60, 62, 60, 54, 46]                   # ventricle position per slice (a smooth anatomy)
    for k, (p, s) in enumerate(zip(prof, shifts)):
        y = y0 + 44 + k * 15
        o.append(f'<rect x="{x0 + 20}" y="{y}" width="170" height="12" fill="#cfcfd4"/>')
        o.append(f'<rect x="{x0 + 20 + p + s}" y="{y}" width="46" height="12" fill="#3a3a3c"/>')
        if s: o.append(f'<rect x="{x0 + 16}" y="{y - 2}" width="178" height="16" fill="none" stroke="{TH}" stroke-width="2"/>')
    # model fit: one smooth brain through all slices
    pts = ' '.join(f'{x0 + 20 + p + 23:.0f},{y0 + 50 + k * 15}' for k, p in enumerate(prof))
    o.append(f'<polyline points="{pts}" fill="none" stroke="{C}" stroke-width="2" stroke-dasharray="5 3"/>')
    o.append(f'<text class="m" x="{x0 + 20}" y="{y0 + 182}">bars: slices (dark = ventricle); dashed: best single brain</text>')
    for i, line in enumerate(note):
        o.append(f'<text class="s" x="{x0 + 214}" y="{y0 + 62 + i * 18}">{line}</text>')
    c = TH if bad else C
    o.append(f'<text class="m" x="{x0 + 214}" y="{y0 + 140}">misfit</text>')
    o.append(f'<rect x="{x0 + 214}" y="{y0 + 147}" width="{200 if bad else 46}" height="14" rx="3" fill="{c}" fill-opacity=".85"/>')


stack(30, 218, [0] * 8, 'Slices where they were acquired', ['All slices agree with one', 'smooth brain: a single ODF ×', 'response per voxel explains', 'every measurement.'], False)
stack(515, 218, [0, 0, 0, 0, 26, 0, 0, 0], 'One slice placed in the wrong position', ['That slice shows ventricle where', 'all others show tissue: no single', 'brain fits both, the misfit grows.', 'Moving it back lowers the misfit.'], True)
o.append('<text class="s" x="30" y="436">The model must be restrictive for this to work: if every volume could have its own image, any motion would fit. One ODF per voxel</text>')
o.append('<text class="s" x="30" y="452">for all 62 volumes leaves no room to absorb a misplaced slice, so misplacement shows up as misfit.</text>')

# ---- 3. block-wise minimisation
o.append('<text class="h" x="30" y="494">3 · MINIMISED ONE BLOCK AT A TIME (block-coordinate descent)</text>')
blocks = [(30, TH, 'θ  motion', 'register (step D)', ['6 parameters per slice group,', 'all groups independent', 'non-convex: smoothed target,', 'coarse to fine']),
          (275, C, 'c  ODF', 'ODF step (A)', ['linear least squares over', 'the whole brain', 'convex: conjugate gradients,', 'warm start']),
          (520, WC, 'w  response', 'response step (A, --joint)', ['small NNLS per voxel,', 'all voxels in parallel', 'convex: Newton + line search;', 'rescale R ↔ c']),
          (765, OM, 'ω  weights', 'outlier rule (step C)', ['not optimised (the minimum', 'would be all weights 0):', 'down-weight slices > 3', 'robust SDs above expected'])]
for x, c, name, step, lines in blocks:
    o.append(f'<rect x="{x}" y="506" width="205" height="122" rx="8" fill="#fff" stroke="{c}" stroke-width="1.8"/>')
    o.append(f'<text class="t" x="{x + 14}" y="530" fill="{c}">{name}</text>')
    o.append(f'<text class="m" x="{x + 14}" y="548">{step}; others fixed</text>')
    for i, l in enumerate(lines):
        o.append(f'<text class="s" x="{x + 14}" y="{570 + i * 15}">{l}</text>')
o.append(f'<path d="M132,628 C132,668 377,668 377,630" stroke="#555" stroke-width="1.4" fill="none" marker-end="url(#ar)" marker-start="url(#ar)"/>')
o.append(f'<text class="s" x="140" y="684">outer loop (epochs): brain ⇄ motion</text>')
o.append(f'<path d="M400,628 C400,656 622,656 622,630" stroke="{WC}" stroke-width="1.4" fill="none" marker-end="url(#ar)" marker-start="url(#ar)"/>')
o.append(f'<text class="s" x="430" y="672" fill="{WC}">inner loop (--joint): ODF ⇄ response</text>')
o.append('<text class="m" x="660" y="660">Each step lowers the same objective; each block</text>')
o.append('<text class="m" x="660" y="675">alone is easy, all blocks together are not.</text>')
o.append('</svg>')
open(os.path.join(HERE, 'objective.svg'), 'w').write('\n'.join(o))
print('objective.svg written')
