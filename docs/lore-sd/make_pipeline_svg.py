#!/usr/bin/env python3
"""Draws pipeline.svg (the overview figure of README.md). The two brain thumbnails are cropped from the sparse
simulation figure (img/slices_sparse.png: b = 0, TE 130 ms, sagittal; uncorrected and joint + robust outliers) and
embedded, because GitHub shows SVGs as images, which cannot load other files. Needs numpy and Pillow."""
import base64, io, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREY, GREEN, INK, SUB, MUTED = '#2a6fbf', '#6e6e73', '#3a8a3a', '#1d1d1f', '#3a3a3c', '#6e6e73'
WM, GM, CSF = '#2a6fbf', '#1a9e77', '#e8613c'


def thumb(y0, y1, w=196, h=122):
    im = Image.open(os.path.join(HERE, 'img', 'slices_sparse.png')).convert('L').crop((563, y0, 856, y1)).resize((w, h), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def sub(t): return f'<tspan baseline-shift="sub" font-size="9">{t}</tspan>'


def box(x, y, w, h, kind='box'):
    style = {'box': 'fill="#fff" stroke="#c7c7cc" stroke-width="1.2"', 'in': 'fill="#f2f2f7" stroke="#c7c7cc" stroke-width="1.2"',
             'new': f'fill="#eaf2fc" stroke="{BLUE}" stroke-width="1.6"', 'out': f'fill="#eef7ee" stroke="{GREEN}" stroke-width="1.4"'}[kind]
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" {style}/>'


def text(x, y, s, cls='s', **kw):
    extra = ' '.join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<text class="{cls}" x="{x}" y="{y}" {extra}>{s}</text>'


def badge(x, y, letter, color=BLUE):
    return f'<circle cx="{x}" cy="{y}" r="12" fill="{color}"/><text class="n" x="{x}" y="{y + 4.5}" text-anchor="middle">{letter}</text>'


def arrow(d, color='#555', marker='ar'):
    return f'<path d="{d}" stroke="{color}" stroke-width="1.4" fill="none" marker-end="url(#{marker})"/>'


def poly(pts, color, w=1.8, dash=None):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round"{d}/>'


o = []
W, H = 1000, 1010
o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">')
o.append('''<defs>
<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker>
<marker id="arb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2a6fbf"/></marker>
<filter id="blur" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3.2"/></filter>
<style>
.t{font-size:15px;font-weight:700;fill:#1d1d1f}.s{font-size:12px;fill:#3a3a3c}.m{font-size:11px;fill:#6e6e73}
.h{font-size:13px;font-weight:700;fill:#6e6e73;letter-spacing:.08em}.n{font-size:13px;font-weight:700;fill:#fff}
.l{font-size:10px;fill:#6e6e73}
</style></defs>''')
o.append(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# ---------------------------------------------------------------- 1. inputs
o.append(text(30, 30, '1 · INPUTS', 'h'))
y0, hh = 44, 196
# dwi
o.append(box(30, y0, 225, hh, 'in')); o.append(text(44, y0 + 24, 'dwi.mif', 't'))
o.append(text(44, y0 + 42, 'original (not resampled) data', 'm'))
o.append(f'<image x="44" y="{y0 + 52}" width="196" height="122" href="{thumb(576, 759)}"/>')
o.append(text(44, y0 + 189, 'slices out of place: motion', 'l'))
# grad: b-tensor glyphs
o.append(box(270, y0, 225, hh, 'in')); o.append(text(284, y0 + 24, 'grad.txt', 't'))
o.append(text(284, y0 + 42, 'x y z  b  b' + sub('Δ') + '  TE', 'm'))
gy = y0 + 92
for cx, rx, ry, lab, bd in [(310, 19, 19, 'spherical', 'b' + sub('Δ') + ' = 0'), (382, 24, 9, 'planar', '(oblate)'),
                            (452, 27, 4, 'linear', 'b' + sub('Δ') + ' = 1')]:
    o.append(f'<ellipse cx="{cx}" cy="{gy}" rx="{rx}" ry="{ry}" fill="{BLUE}" fill-opacity=".18" stroke="{BLUE}" stroke-width="1.4"/>')
    o.append(text(cx, gy + 38, lab, 'l', text_anchor='middle')); o.append(text(cx, gy + 51, bd, 'l', text_anchor='middle'))
o.append(text(284, y0 + 172, '× b = 0 … 5000 s/mm²', 'm'))
o.append(text(284, y0 + 187, '× TE = 69, 96, 130 ms', 'm'))
# mask
o.append(box(510, y0, 225, hh, 'in')); o.append(text(524, y0 + 24, 'mask.mif', 't'))
o.append(text(524, y0 + 42, 'brain, in the reference frame', 'm'))
brain = 'M552,{a} C552,{b} 590,{c} 625,{c} C668,{c} 700,{b} 700,{a} C700,{d} 680,{e} 655,{e} L600,{e} C572,{e} 552,{d} 552,{a} Z'
yy = y0 + 112
o.append(f'<path d="{brain.format(a=yy, b=yy - 42, c=yy - 58, d=yy + 32, e=yy + 46)}" fill="#d9e6f6" stroke="{BLUE}" stroke-width="1.4"/>')
o.append(f'<path d="{brain.format(a=yy, b=yy - 49, c=yy - 66, d=yy + 38, e=yy + 54).replace("552", "544").replace("700", "708")}" fill="none" stroke="{GREY}" stroke-width="1.2" stroke-dasharray="4 3"/>')
o.append(text(524, y0 + 187, 'dashed: dilate 1–2 voxels', 'l'))
# LoRE-SD response curves
o.append(box(750, y0, 220, hh, 'new')); o.append(text(764, y0 + 24, 'LoRE-SD fit → rf.mif', 't'))
o.append(text(764, y0 + 42, 'response per voxel, per shell', 'm'))
px0, py0, pw, ph = 772, y0 + 58, 180, 100
o.append(f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="#c7c7cc"/><line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="#c7c7cc"/>')
shells_wm = [.42, 1, .44, .22, 1.48, .41, .71, .27, .1, .46, .65, .16, .29]
shells_csf = [.07, 1, .07, .02, 1.03, .03, .08, .02, .01, .07, .95, .02, .06]
for vals, col in [(shells_wm, WM), (shells_csf, CSF)]:
    o.append(poly([(px0 + 7 + i * 13.5, py0 + ph - 4 - v / 1.55 * (ph - 8)) for i, v in enumerate(vals)], col, 1.6))
o.append(text(px0 + 4, py0 + ph + 14, 'shells →', 'l'))
o.append(f'<circle cx="{px0 + 92}" cy="{py0 + ph + 10}" r="3.5" fill="{WM}"/>' + text(px0 + 99, py0 + ph + 14, 'WM', 'l'))
o.append(f'<circle cx="{px0 + 130}" cy="{py0 + ph + 10}" r="3.5" fill="{CSF}"/>' + text(px0 + 137, py0 + ph + 14, 'CSF', 'l'))
o.append(text(764, y0 + 187, 'l = 0 shown (also l = 2, 4, 6)', 'l'))

# ---------------------------------------------------------------- 2. set-up
o.append(text(30, 276, '2 · SET-UP', 'h'))
o.append(arrow('M382,240 V284')); o.append(arrow('M860,240 V284'))
sy = 290
o.append(box(30, sy, 455, 128, 'new'))
o.append(text(44, sy + 24, 'Placeholder b-value per (b, b' + sub('Δ') + ', TE)', 't'))
for i, (k, v) in enumerate([('b 1000, planar, TE 96', '500'), ('b 1000, linear, TE 69', '800'), ('b 2000, linear, TE 130', '3800')]):
    yy = sy + 48 + i * 24
    o.append(f'<rect x="44" y="{yy - 13}" width="168" height="19" rx="9" fill="#fff" stroke="#c7c7cc"/>' + text(54, yy, k, 'm'))
    o.append(arrow(f'M218,{yy - 4} H246', BLUE, 'arb'))
    o.append(f'<rect x="250" y="{yy - 13}" width="52" height="19" rx="9" fill="{BLUE}"/>' + text(276, yy, v, 'n', text_anchor='middle', font_size='11'))
o.append(text(316, sy + 50, 'SHARD groups shells by b', 's'))
o.append(text(316, sy + 66, 'only: one placeholder', 's'))
o.append(text(316, sy + 82, 'keeps every shape and TE', 's'))
o.append(text(316, sy + 98, 'apart; true table returns', 's'))
o.append(text(316, sy + 114, 'at the end', 's')); o.append(text(44, sy + 120, 'example mapping', 'l'))

o.append(box(500, sy, 470, 128, 'new'))
o.append(text(514, sy + 24, 'Response on the recon grid + atoms (loreatoms)', 't'))
gx, gy = 520, sy + 40
for i in range(7):              # Da (rows, from top: high) x Dr (columns) lower triangle: Da >= Dr
    for j in range(7):
        if j <= 6 - i:
            o.append(f'<circle cx="{gx + j * 13}" cy="{gy + i * 10}" r="3.4" fill="{BLUE}" fill-opacity="{0.35 + 0.09 * j}"/>')
o.append(text(gx - 4, gy + 80, 'D' + sub('a') + ' ≥ D' + sub('r') + ', × 7 T2', 'l'))
o.append(text(616, sy + 50, '163 Gaussian atoms (zonal SH per shell)', 's'))
o.append(text(616, sy + 70, 'R(x) = Σ' + sub('k') + ' w' + sub('k') + '(x) · atom' + sub('k') + ',  w ≥ 0', 's', font_style='italic'))
o.append(text(616, sy + 90, 'rf.mif → SHARD shell order, scaled to', 's'))
o.append(text(616, sy + 106, 'max R(s, 0) = 1; the ODF carries the scale', 's'))

# ---------------------------------------------------------------- 3. epoch loop
o.append(text(30, 452, '3 · EPOCH LOOP  ×5  (2 per volume, 3 per slice group), THEN A FINAL RECONSTRUCTION (A)', 'h'))
o.append(arrow('M500,418 V440'))
o.append('<rect x="30" y="462" width="940" height="372" rx="12" fill="#fafafa" stroke="#d1d1d6" stroke-dasharray="5 4"/>')
# A
ax, ay = 46, 478
o.append(box(ax, ay, 452, 274, 'new')); o.append(badge(ax + 22, ay + 22, 'A'))
o.append(text(ax + 42, ay + 27, 'Reconstruct (dwirecon -response -atoms)', 't'))
o.append(text(ax + 16, ay + 50, 'Every slice of every volume, at its own motion, fits', 's'))
o.append(text(ax + 16, ay + 70, 'S(x, s, u) = Σ' + sub('l') + ' R(x, s, l) · Σ' + sub('m') + ' c' + sub('lm') + '(x) Y' + sub('lm') + '(u)', 's', font_style='italic', font_size='13'))
# visual: R matrix x ODF glyph = signal on all shells
mx, my = ax + 18, ay + 84
rng = np.random.default_rng(3)
Rm = np.abs(np.array(shells_wm))[:, None] * np.array([1, .55, .3, .12])[None, :] * (1 + .2 * rng.standard_normal((13, 4)))
for i in range(13):
    for j in range(4):
        v = min(1, Rm[i, j] / 1.2)
        o.append(f'<rect x="{mx + j * 11}" y="{my + i * 5.4}" width="10" height="4.6" fill="{BLUE}" fill-opacity="{0.12 + 0.85 * v:.2f}"/>')
o.append(text(mx - 2, my + 82, 'R(x): shells × l', 'l'))
o.append(text(mx + 54, my + 40, '×', 't'))
cx0, cy0 = mx + 100, my + 34            # ODF glyph: two crossing lobes
for ang in (20, 105):
    a = np.deg2rad(ang)
    pts = []
    for t in np.linspace(0, 2 * np.pi, 80):
        r = 26 * abs(np.cos(t)) ** 3 + 3
        pts.append((cx0 + r * np.cos(t + a), cy0 - r * np.sin(t + a)))
    o.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{GM}" fill-opacity=".35" stroke="{GM}" stroke-width="1.2"/>')
o.append(text(cx0 - 22, my + 82, 'ODF c(x)', 'l'))
o.append(text(mx + 140, my + 40, '=', 't'))
for k in range(3):                       # signal on three shells: same shape, shell-specific size
    sc = [1, .62, .34][k]; cx1 = mx + 178 + k * 46
    for ang in (20, 105):
        a = np.deg2rad(ang); pts = []
        for t in np.linspace(0, 2 * np.pi, 60):
            r = sc * (14 + 10 * abs(np.cos(t)) ** 2)
            pts.append((cx1 + r * np.cos(t + a), cy0 - r * np.sin(t + a)))
        o.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{BLUE}" fill-opacity=".14" stroke="{BLUE}" stroke-width="1"/>')
o.append(text(mx + 170, my + 82, 'signal, every shell', 'l'))
o.append(text(mx + 302, my + 22, 'one ODF per', 'm')); o.append(text(mx + 302, my + 36, 'voxel for all', 'm'))
o.append(text(mx + 302, my + 50, 'shells: lmax 6', 'm')); o.append(text(mx + 302, my + 64, '= 28 unknowns', 'm'))
# inner loop
by = ay + 196
o.append(f'<rect x="{ax + 16}" y="{by}" width="190" height="64" rx="6" fill="#fff" stroke="{BLUE}"/>')
o.append(text(ax + 28, by + 20, 'ODF step', 't', font_size='13'))
o.append(text(ax + 28, by + 37, 'R fixed; conjugate gradients', 'm')); o.append(text(ax + 28, by + 52, 'on the slice-weighted misfit', 'm'))
o.append(f'<rect x="{ax + 246}" y="{by}" width="190" height="64" rx="6" fill="#fff" stroke="{BLUE}"/>')
o.append(text(ax + 258, by + 20, 'Response step', 't', font_size='13'))
o.append(text(ax + 258, by + 37, 'c fixed; NNLS on the atom', 'm')); o.append(text(ax + 258, by + 52, 'weights, Newton + line search', 'm'))
o.append(f'<path d="M{ax + 206},{by + 20} C{ax + 218},{by + 6} {ax + 234},{by + 6} {ax + 246},{by + 20}" stroke="{BLUE}" stroke-width="1.6" fill="none" marker-end="url(#arb)"/>')
o.append(f'<path d="M{ax + 246},{by + 44} C{ax + 234},{by + 58} {ax + 218},{by + 58} {ax + 206},{by + 44}" stroke="{BLUE}" stroke-width="1.6" fill="none" marker-end="url(#arb)"/>')
o.append(text(ax + 16, by - 6, 'with --joint, alternate (from round 2):', 'l'))

# B: registration target
bx, by_, bw, bh = 514, 478, 214, 124
o.append(box(bx, by_, bw, bh)); o.append(badge(bx + 22, by_ + 22, 'B', GREY))
o.append(text(bx + 42, by_ + 27, 'Registration target', 't'))
for k, (cx, blur) in enumerate([(bx + 40, True), (bx + 104, False)]):
    g = f' filter="url(#blur)"' if blur else ''
    o.append(f'<g{g}><ellipse cx="{cx}" cy="{by_ + 70}" rx="26" ry="20" fill="#bcd0ea"/><ellipse cx="{cx - 8}" cy="{by_ + 66}" rx="7" ry="11" fill="{BLUE}"/><ellipse cx="{cx + 10}" cy="{by_ + 74}" rx="5" ry="6" fill="{BLUE}"/></g>')
o.append(arrow(f'M{bx + 70},{by_ + 70} H{bx + 76}'))
o.append(text(bx + 142, by_ + 58, 'smooth', 'm')); o.append(text(bx + 142, by_ + 72, '3 → 1.2 vox', 'm'))
o.append(text(bx + 142, by_ + 86, '+ low rank', 'm'))
o.append(text(bx + 14, by_ + 112, 'msshsvd: orders 4 / 2 / 0', 'l'))

# C: slice weights heatmap
cx_, cy_, cw, ch = 742, 478, 214, 124
o.append(box(cx_, cy_, cw, ch, 'new')); o.append(badge(cx_ + 22, cy_ + 22, 'C'))
o.append(text(cx_ + 42, cy_ + 27, 'Slice weights', 't'))
rng = np.random.default_rng(5)
nz, nv = 7, 12
Wm = np.ones((nz, nv)); Wm[rng.integers(0, nz, 6), rng.integers(0, nv, 6)] = rng.uniform(0, .3, 6); Wm[2:5, 8] = .15
for i in range(nz):
    for j in range(nv):
        f = '#0b3d7a' if Wm[i, j] < .5 else '#e8eef7'
        o.append(f'<rect x="{cx_ + 14 + j * 7.4}" y="{cy_ + 40 + i * 7.4}" width="6.6" height="6.6" fill="{f}"/>')
o.append(text(cx_ + 14, cy_ + 108, 'slice × volume; dark = weight &lt; 0.5', 'l'))
o.append(text(cx_ + 112, cy_ + 48, 'log error =', 'm')); o.append(text(cx_ + 112, cy_ + 62, 'slice + shell + r', 'm'))
o.append(text(cx_ + 112, cy_ + 76, 'z &gt; 3 robust SD', 'm')); o.append(text(cx_ + 112, cy_ + 90, '→ down-weight', 'm'))

# D: register slices
dx, dy, dw, dh = 742, 616, 214, 120
o.append(box(dx, dy, dw, dh)); o.append(badge(dx + 22, dy + 22, 'D', GREY))
o.append(text(dx + 42, dy + 27, 'Register slices', 't'))
o.append(f'<rect x="{dx + 20}" y="{dy + 46}" width="80" height="52" fill="#f2f2f7" stroke="#c7c7cc"/>')
o.append(f'<g transform="rotate(-14 {dx + 60} {dy + 70})"><rect x="{dx + 14}" y="{dy + 66}" width="92" height="8" fill="none" stroke="{CSF}" stroke-width="1.4" stroke-dasharray="3 2"/></g>')
o.append(f'<rect x="{dx + 14}" y="{dy + 66}" width="92" height="8" fill="{BLUE}" fill-opacity=".5" stroke="{BLUE}"/>')
o.append(f'<path d="M{dx + 108},{dy + 54} C{dx + 118},{dy + 60} {dx + 118},{dy + 66} {dx + 110},{dy + 70}" stroke="{GREY}" stroke-width="1.3" fill="none" marker-end="url(#ar)"/>')
o.append(text(dx + 124, dy + 56, 'rigid, per', 'm')); o.append(text(dx + 124, dy + 70, 'multiband', 'm')); o.append(text(dx + 124, dy + 84, 'group', 'm'))
o.append(text(dx + 14, dy + 112, 'per volume in rounds 1–2', 'l'))

# E: motion filter
ex, ey, ew, eh = 514, 616, 214, 120
o.append(box(ex, ey, ew, eh)); o.append(badge(ex + 22, ey + 22, 'E', GREY))
o.append(text(ex + 42, ey + 27, 'Filter motion', 't'))
t = np.linspace(0, 1, 90); rng = np.random.default_rng(1)
smooth = .5 + .3 * np.sin(2 * np.pi * 1.3 * t) + np.where((t > .55) & (t < .7), .55, 0)
noisy = smooth + .09 * rng.standard_normal(len(t)); noisy[rng.integers(0, 90, 4)] += .5
X = ex + 16 + t * 182
o.append(poly(list(zip(X, ey + 98 - noisy * 38)), '#aeaeb2', 1.1))
o.append(poly(list(zip(X, ey + 98 - smooth * 38)), BLUE, 2))
o.append(text(ex + 14, ey + 112, 'grey: estimates; blue: median filtered', 'l'))

# loop arrows
o.append(arrow(f'M{ax + 452},{ay + 40} H{bx - 2}'))
o.append(arrow(f'M{bx + bw},{by_ + 40} H{cx_ - 2}'))
o.append(arrow(f'M{cx_ + cw / 2},{cy_ + ch} V{dy - 2}'))
o.append(arrow(f'M{dx},{dy + 60} H{ex + ew + 2}'))
o.append(arrow(f'M{ex + 107},{ey + eh} V{ey + eh + 34} H{ax + 226} V{ay + 276}'))
o.append(text(ex - 168, ey + eh + 28, 'next round: new motion + weights', 's'))
o.append(text(46, 820, "Blue = changed or added w.r.t. SHARD's dwimotioncorrect. Optional field map: mrfieldunwarp before every A.", 'm'))

# ---------------------------------------------------------------- 4. output
o.append(text(30, 870, '4 · OUTPUT', 'h'))
o.append(arrow('M500,834 V858'))
oy = 880
o.append(box(30, oy, 455, 118, 'out'))
o.append(f'<image x="44" y="{oy + 10}" width="158" height="98" href="{thumb(1515, 1698, 158, 98)}"/>')
o.append(text(216, oy + 26, 'dwi_shard.mif', 't'))
o.append(text(216, oy + 46, 'every acquired encoding, on the', 's'))
o.append(text(216, oy + 62, 'input grid, with the true table', 's'))
o.append(text(216, oy + 78, '(grad_shard_true.txt): fit', 's'))
o.append(text(216, oy + 94, 'LoRE-SD / microfit on this', 's'))
o.append(box(500, oy, 470, 118, 'out'))
o.append(text(514, oy + 26, 'motion.txt · sliceweights.txt · odf_shard.mif', 't'))
o.append(text(514, oy + 48, 'rigid motion per slice group, weight per slice,', 's'))
o.append(text(514, oy + 64, 'reconstructed ODF, and (--joint) the response', 's'))
o.append(text(514, oy + 80, 'estimated from the motion-corrected slices', 's'))
o.append(text(514, oy + 104, 'Thumbnails: sparse simulation, b = 0, sagittal (input vs output).', 'l'))
o.append('</svg>')
open(os.path.join(HERE, 'pipeline.svg'), 'w').write('\n'.join(o))
print('pipeline.svg written')
