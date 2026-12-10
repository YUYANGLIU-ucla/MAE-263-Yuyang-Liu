"""
make_figures_slides.py -- figures for the final presentation (16:9 slides), drawn at the
size they are shown on a 13.33 in wide slide, with presentation-size type.
    python make_figures_slides.py          (about 3 minutes)
Reads results/search_final.json, map_final.csv, montecarlo.json, convergence_final.json;
writes figures/slide_*.png.
MAE 263F (Fall 2026), Yuyang Liu.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from beam import Beam
from snap import buckle, trigger
from closing import close
from design import DELTA, STRAIN_LIM, F_REQ
from cycle import full_cycle

INK, MUTED, GRID = '#14213D', '#5B6475', '#C9CED8'
BLUE, ORANGE = '#2a78d6', '#eb6834'
BLUES = ['#b7d3f6', '#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#0d366b']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 20,
    'axes.labelsize': 20, 'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18,
    'axes.linewidth': 1.2, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.size': 6, 'ytick.major.size': 6, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
    'legend.frameon': False, 'lines.linewidth': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
})


def save(fig, name):
    fig.savefig(f'figures/{name}.png', dpi=300, transparent=True, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


beam = Beam(N=40)
ms = beam.tstar * 1e3
sr = json.load(open('results/search_final.json'))
eps, s_a, l_a = sr['x']
qo = buckle(beam, eps)[0]
w0 = beam.ymid(qo)
X, Y = qo[0::2] / beam.L, qo[1::2] * 1e3
trs = [trigger(beam, qo, s_a, l_a, sign=s) for s in (+1.0, -1.0)]
tr = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + DELTA) * tr['kcrit'] / beam.L)
patch = beam.patch_weights(s_a, l_a) > 0          # interior nodes under the patch
VS = 3.0                                          # vertical exaggeration of the shape drawings


def clamps(ax, y0=0.0, h=2.2):
    for x0 in (-0.045, 1.0):
        ax.add_patch(plt.Rectangle((x0, y0 - h), 0.045, 2 * h, color=GRID, lw=0))

# ---------------------------------------------------------------- 1. cover: the closing action
# final design with the pulse command; shapes up to the end of the stroke (height x3)
rp = close(beam, qo, k0, mode='pulse', t_max=0.4, stop_when_safe=False, record=True, store_every=10)
tt = np.array([t for t, _ in rp['shapes']]) * ms
t_end = rp['t_end_stroke'] * ms
fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.plot(X, VS * Y, color=BLUES[0], lw=3)
for c, tq in zip(BLUES[1:], np.linspace(0, t_end, 6)[1:]):
    q = rp['shapes'][int(np.argmin(np.abs(tt - tq)))][1]
    ax.plot(q[0::2] / beam.L, VS * q[1::2] * 1e3, color=c, lw=3)
ax.plot(X, -VS * Y, color=INK, lw=2, ls=(0, (4, 3)))
ax.plot(X[1:-1][patch], VS * Y[1:-1][patch] + 2.2, color=ORANGE, lw=7, solid_capstyle='butt')
clamps(ax)
ax.text(0.5, VS * w0 * 1e3 + 4.0, 'open,  t = 0', ha='center', fontsize=18, color=MUTED)
ax.text(0.5, -VS * w0 * 1e3 - 6.5, f'closed,  t = {t_end:.1f} ms', ha='center', fontsize=18, color=INK)
ax.set_xlim(-0.06, 1.06); ax.set_ylim(-VS * w0 * 1e3 - 8, VS * w0 * 1e3 + 8)
ax.axis('off')
save(fig, 'slide_hero')

# ---------------------------------------------------------------- 2. the problem
# open state, its mirror image and the patch of the final design (height x3)
H0 = VS * w0 * 1e3                                # drawn height of the arches
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.plot(X, VS * Y, color=BLUE, lw=3.5)
ax.plot(X, -VS * Y, color=MUTED, lw=2.5, ls=(0, (4, 3)))
ax.plot(X[1:-1][patch], VS * Y[1:-1][patch] + 2.0, color=ORANGE, lw=8, solid_capstyle='butt')
clamps(ax, h=3.0)
for x_tail, x_head in ((-0.20, -0.055), (1.20, 1.055)):           # the clamps are pushed together
    ax.annotate('', xy=(x_head, 0), xytext=(x_tail, 0), arrowprops=dict(arrowstyle='->', lw=2.5, color=INK))
ax.text(1.13, -4.0, 'end\nshortening ' + r'$\varepsilon$', ha='center', va='top', fontsize=18)
xp = s_a + 0.03
ax.annotate('actuator patch:\nposition $s_a$, length $\\ell_a$', xy=(xp, VS * np.interp(xp, X, Y) + 3.2),
            xytext=(0.0, H0 + 5.0), fontsize=18, color=ORANGE, va='bottom',
            arrowprops=dict(arrowstyle='-', lw=1.5, color=ORANGE, shrinkA=2, shrinkB=0))
ax.text(0.76, 16.0, 'open', ha='left', va='bottom', fontsize=18, color=BLUE)
ax.text(0.24, -16.0, 'closed', ha='right', va='top', fontsize=18, color=MUTED)
ax.annotate('', xy=(0.5, -H0 - 0.6), xytext=(0.5, -H0 - 9.0),     # point load at the midpoint
            arrowprops=dict(arrowstyle='->', lw=2.5, color=INK))
ax.text(0.53, -H0 - 5.0, r'holding force $F_{\rm hold}$', va='center', fontsize=18)
ax.set_xlim(-0.22, 1.25); ax.set_ylim(-H0 - 10, H0 + 15)
ax.axis('off')
save(fig, 'slide_schematic')

# ---------------------------------------------------------------- 3. why the ringing matters
# optimum of the first final search (it only counted the strain up to t_safe)
prev = sr['references']['previous_search']
e_p, s_p, l_p = prev['eps'], prev['s_a'], prev['l_a']
qo_p = buckle(beam, e_p)[0]
trp = [trigger(beam, qo_p, s_p, l_p, sign=s) for s in (+1.0, -1.0)]
trp = min([t for t in trp if t['kcrit'] is not None], key=lambda t: t['W_act'])
k0_p = beam.kappa0(s_p, l_p, trp['sign'] * (1 + DELTA) * trp['kcrit'] / beam.L)
rr = close(beam, qo_p, k0_p, mode='pulse', t_max=30.0 / ms, stop_when_safe=False, record=True)   # 30 ms
H = rr['hist']
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.plot(H[:, 0] * ms, H[:, 4] * 100, color=BLUE, lw=2.2)
ax.axhline(STRAIN_LIM * 100, color=INK, lw=1.5, ls='--')
ax.text(29.5, 1.03, 'limit 1%', ha='right', va='bottom', fontsize=18)
for t_, lab, dx, ha in ((rr['t_off'], 'actuator\noff', -0.4, 'right'),
                        (rr['t_safe'], 'closed state\nguaranteed', 0.4, 'left')):
    ax.axvline(t_ * ms, color=MUTED, lw=1.5, ls=':')
    ax.text(t_ * ms + dx, 0.06, lab, fontsize=18, color=MUTED, va='bottom', ha=ha)
i_pk = int(np.argmax(H[:, 4]))
ax.plot(H[i_pk, 0] * ms, H[i_pk, 4] * 100, 'o', color=ORANGE, ms=12)
ax.annotate(f'peak {H[i_pk, 4]*100:.2f}% at {H[i_pk, 0]*ms:.1f} ms', (H[i_pk, 0] * ms, H[i_pk, 4] * 100),
            xytext=(H[i_pk, 0] * ms + 1.2, 1.27), fontsize=18, color=ORANGE, va='center',
            arrowprops=dict(arrowstyle='-', lw=1.5, color=ORANGE, shrinkA=2, shrinkB=7))
ax.set_xlim(0, max(30.0, H[-1, 0] * ms)); ax.set_ylim(0, 1.35)
ax.set_xlabel('Time after the command, $t$ [ms]'); ax.set_ylabel(r'Max. strain, $\epsilon(t)$ [%]')
save(fig, 'slide_ringing')

# ---------------------------------------------------------------- 4. hold vs pulse
# final design, zeta = 0.02: command held vs switched off at the end of the stroke
fig, ax = plt.subplots(figsize=(7.0, 4.2))
res = {}
for mode, c, ls in (('hold', ORANGE, '-'), ('pulse', BLUE, '-')):
    r = close(beam, qo, k0, mode=mode, zeta=0.02, t_max=3.0, stop_when_safe=False, record=True)
    res[mode] = r
    ax.plot(r['hist'][:, 0] * ms, r['hist'][:, 1], color=c, ls=ls, lw=2.2,
            label='command held' if mode == 'hold' else 'switched off at end of stroke')
ax.axhline(0, color=GRID, lw=1.2)
ax.set_xlim(0, 141); ax.set_ylim(-1.35, 1.35)
ax.set_xlabel('Time, $t$ [ms]'); ax.set_ylabel(r'Midpoint, $w/w_0$ [–]')
ax.legend(loc='upper right', borderaxespad=0.1)
save(fig, 'slide_hold_pulse')

# ---------------------------------------------------------------- 5. design map at eps_min
# the 143 designs at eps_min from map_final.csv
mp = np.genfromtxt('results/map_final.csv', delimiter=',', names=True)
sa_m, la_m = np.unique(mp['s_a']), np.unique(mp['l_a'])
Wm = np.full((len(la_m), len(sa_m)), np.nan)
Sm, SWm = Wm.copy(), np.zeros_like(Wm)
for r in mp:
    i, j = np.searchsorted(la_m, r['l_a']), np.searchsorted(sa_m, r['s_a'])
    Wm[i, j], Sm[i, j], SWm[i, j] = r['W_act'] * 1e3, r['strain'], r['switched']
fig, ax = plt.subplots(figsize=(6.8, 4.0))
cmap = plt.get_cmap('Blues').copy()
dsa, dla = sa_m[1] - sa_m[0], la_m[1] - la_m[0]
A = np.where(SWm > 0, Wm, np.nan)
pc = ax.pcolormesh(np.r_[sa_m - dsa / 2, sa_m[-1] + dsa / 2], np.r_[la_m - dla / 2, la_m[-1] + dla / 2],
                   np.ma.masked_invalid(A), cmap=cmap, norm=mc.LogNorm(vmin=np.nanmin(A), vmax=np.nanmax(A)),
                   edgecolors='white', linewidth=0.8)
jj, ii = np.meshgrid(np.arange(len(sa_m)), np.arange(len(la_m)))
bad = (SWm > 0) & (Sm > STRAIN_LIM)
ax.plot(sa_m[jj[bad]], la_m[ii[bad]], 'o', color=ORANGE, ms=6, mew=0, label='strain over 1%')
ax.plot(s_a, l_a, '*', color=INK, ms=22, mew=0, label='final design')
cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.06)
t = [v for v in (0.1, 0.2, 0.5, 1.0, 2.0) if np.nanmin(A) <= v <= np.nanmax(A)]
cb.set_ticks(t); cb.set_ticklabels([f'{v:g}' for v in t]); cb.ax.minorticks_off()
cb.set_label(r'Actuator work, $W_{\rm act}$ [mJ]'); cb.outline.set_linewidth(0.8)
ax.set_xlabel('Patch position, $s_a$ [–]'); ax.set_ylabel(r'Patch length, $\ell_a$ [–]')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2, handletextpad=0.2)
save(fig, 'slide_map')

# ---------------------------------------------------------------- 6. Monte Carlo
# the 60 samples from montecarlo.json, final and robust design
mc_ = json.load(open('results/montecarlo.json'))['designs']
fig, ax = plt.subplots(figsize=(7.2, 3.7))
for name, c, mk, lab in (('nominal', ORANGE, 'x', 'final design'), ('robust', BLUE, 'o', 'robust design')):
    R = mc_[name]['results']
    F = np.array([r['F_hold'] for r in R]); S = np.array([r['strain'] for r in R]) * 100
    ax.plot(S, F, mk, color=c, ms=9, mew=2.0, mfc='none' if mk == 'o' else c,
            label=f'{lab}: {mc_[name]["success"]*100:.0f}% meet all')
ax.axhline(F_REQ, color=INK, lw=1.5, ls='--')
ax.axvline(STRAIN_LIM * 100, color=INK, lw=1.5, ls='--')
ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.set_xlabel(r'Largest bending strain, $\epsilon_{\max}$ [%]'); ax.set_ylabel(r'Force, $F_{\rm hold}$ [N]')
ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=1, borderaxespad=0.2, handletextpad=0.3)
save(fig, 'slide_montecarlo')

# ---------------------------------------------------------------- 7. backup: mesh convergence
# mesh study of the final design, relative to N = 160
cv = np.array(json.load(open('results/convergence_final.json'))['mesh'])
fig, ax = plt.subplots(figsize=(7.0, 4.2))
for j, lab, c, mk in ((4, 'largest strain', ORANGE, 's'), (2, r'work $W_{\rm act}$', BLUE, 'o'),
                      (3, r'holding force $F_{\rm hold}$', MUTED, '^')):
    ax.semilogx(cv[:, 0], cv[:, j] / cv[-1, j], color=c, marker=mk, ms=10, lw=2.2, label=lab, base=2)
ax.axhline(1.0, color=GRID, lw=1.2)
ax.set_xticks(cv[:, 0]); ax.set_xticklabels([f'{n:.0f}' for n in cv[:, 0]]); ax.minorticks_off()
ax.set_ylim(0.935, 1.022)                         # room for the legend below the data
ax.set_xlabel('Number of edges, $N$ [–]'); ax.set_ylabel(r'Relative, $X/X_{160}$ [–]')
ax.legend(loc='lower right', borderaxespad=0.1)
save(fig, 'slide_convergence')

# ---------------------------------------------------------------- 8. backup: open-close-open
# patch A closes, patch B (at 1 - s_a, other face) reopens
c = full_cycle(beam, eps, s_a, l_a)
HA, HB = c['hist_A'], c['hist_B']
tA = HA[:, 0] * ms
tB = (HB[:, 0] + HA[-1, 0]) * ms
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.plot(tA, HA[:, 1], color=BLUE, lw=2.2, label='patch A closes')
ax.plot(tB, HB[:, 1], color=ORANGE, lw=2.2, label='patch B reopens')
ax.axhline(0, color=GRID, lw=1.2)
ax.set_xlabel('Time, $t$ [ms]'); ax.set_ylabel(r'Midpoint, $w/w_0$ [–]')
ax.set_ylim(-1.4, 1.9)
ax.legend(loc='upper center', ncol=2, borderaxespad=0.1, handlelength=1.2, columnspacing=1.2)
save(fig, 'slide_cycle')
print('slide figures written: hold settled', res['hold']['settled'], 'pulse settled after',
      f"{res['pulse']['t_settle']*ms:.1f} ms")
