"""
make_figures_slides_v2.py -- figures for the reworked presentation (Dec 9 talk).
    python make_figures_slides_v2.py [name ...]     (all figures: about 2 minutes)
Names: der, equations, validation, snapshots, ringing, map, montecarlo.
Reads results/search_final.json, validation.json, map_final.csv, montecarlo.json;
writes figures/v2/*.png. Same simulation code as the report figures.
MAE 263F (Fall 2026), Yuyang Liu.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from beam import Beam
from snap import buckle, trigger
from closing import close
from design import DELTA, STRAIN_LIM, F_REQ
import theory

INK, MUTED, GRID = '#14213D', '#5B6475', '#C9CED8'
BLUE, ORANGE, DARK, LIGHT = '#2774AE', '#eb6834', '#00375B', '#DAE6F4'
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 18,
    'axes.labelsize': 18, 'xtick.labelsize': 16, 'ytick.labelsize': 16, 'axes.linewidth': 1.2,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'legend.frameon': False,
    'lines.linewidth': 2.5, 'axes.spines.top': False, 'axes.spines.right': False})
os.makedirs('figures/v2', exist_ok=True)
WANT = set(sys.argv[1:]) or {'der', 'equations', 'validation', 'snapshots', 'ringing', 'map', 'montecarlo'}


def save(fig, name):
    fig.savefig(f'figures/v2/{name}.png', dpi=300, transparent=True, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


beam = Beam(N=40)
ms = beam.tstar * 1e3
sr = json.load(open('results/search_final.json'))
eps, s_a, l_a = sr['x']


def setup(e, s, l):
    """Open state and the natural curvature of the command for patch (s, l) at end shortening e."""
    qo = buckle(beam, e)[0]
    trs = [trigger(beam, qo, s, l, sign=g) for g in (+1.0, -1.0)]
    tr = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
    return qo, beam.kappa0(s, l, tr['sign'] * (1 + DELTA) * tr['kcrit'] / beam.L)


def clamp_block(ax, x0, y0, w, h):
    ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor=GRID, edgecolor=MUTED, lw=1.2, hatch='///'))


# ------------------------------------------------------------------ 1. DER schematic
if 'der' in WANT:
    n = 9                                             # a few nodes of the strip, drawn larger
    x = np.linspace(0, 1, n)
    y = 0.30 * np.sin(np.pi * x) ** 2
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    clamp_block(ax, -0.1, -0.09, 0.1, 0.18); clamp_block(ax, 1.0, -0.09, 0.1, 0.18)
    pnodes = [2, 3]                                   # nodes under the patch
    ax.plot(x, y, color=BLUE, lw=3, zorder=2)
    xp = np.r_[(x[1] + x[2]) / 2, x[2], x[3], (x[3] + x[4]) / 2]; yp = np.r_[(y[1] + y[2]) / 2, y[2], y[3], (y[3] + y[4]) / 2]
    ax.plot(xp, yp + 0.035, color=ORANGE, lw=9, solid_capstyle='butt', zorder=1)
    for i in range(n):
        c = ORANGE if i in pnodes else (MUTED if i in (0, n - 1) else BLUE)
        ax.plot(x[i], y[i], 'o', ms=13, mfc='white', mec=c, mew=2.5, zorder=3)
    # turning angle at node 5
    k = 5
    d_in = np.array([x[k] - x[k - 1], y[k] - y[k - 1]]); d_in /= np.linalg.norm(d_in)
    ext = np.array([x[k], y[k]]) + 0.2 * d_in
    ax.plot([x[k], ext[0]], [y[k], ext[1]], color=MUTED, lw=1.5, ls='--')
    a0 = np.degrees(np.arctan2(d_in[1], d_in[0]))
    d_out = np.array([x[k + 1] - x[k], y[k + 1] - y[k]]); a1 = np.degrees(np.arctan2(d_out[1], d_out[0]))
    from matplotlib.patches import Arc
    ax.add_patch(Arc((x[k], y[k]), 0.3, 0.3, theta1=min(a0, a1), theta2=max(a0, a1), color=INK, lw=1.5))
    ax.text(x[k] + 0.17, y[k] + 0.005, r'$\varphi_i$', fontsize=20, va='center')
    ax.annotate(r'node $i$: $(x_i, y_i)$', (x[k], y[k]), xytext=(x[k] - 0.08, 0.45), fontsize=16,
                arrowprops=dict(arrowstyle='-', lw=1.2, color=MUTED, shrinkB=8))
    m = (x[7] + x[8]) / 2, (y[7] + y[8]) / 2
    ax.annotate(r'edge, length $\Delta l$', m, xytext=(0.86, 0.36), fontsize=16, ha='left',
                arrowprops=dict(arrowstyle='-', lw=1.2, color=MUTED, shrinkB=4))
    ax.text(0.02, 0.36, r'patch: $\kappa^0_i \neq 0$', color=ORANGE, fontsize=16, ha='left')
    ax.text(0.5, -0.11, r'other nodes: $\kappa^0_i = 0$', color=BLUE, fontsize=16, ha='center')
    ax.text(-0.05, -0.15, 'clamped', color=MUTED, fontsize=15, ha='center')
    ax.text(1.05, -0.15, 'clamped', color=MUTED, fontsize=15, ha='center')
    ax.set_xlim(-0.13, 1.3); ax.set_ylim(-0.19, 0.5); ax.set_aspect('equal'); ax.axis('off')
    save(fig, 'der')

# ------------------------------------------------------------------ 2. equations as typeset images
if 'equations' in WANT:
    eqs = {'eq_motion': r'$\mathbf{M}\,\ddot{\mathbf{q}} + \mathbf{C}\,\dot{\mathbf{q}} + \nabla E(\mathbf{q}) = \mathbf{0}$',
           'eq_energy': r'$E = \sum_{\rm edges}\frac{1}{2}EA\,\Delta l\left(\frac{|\mathbf{e}|}{\Delta l}-1\right)^{2}'
                        r' + \sum_{\rm nodes}\frac{1}{2}\frac{EI}{l_i}\left(\kappa_i-\kappa^0_i\right)^{2}$',
           'eq_kappa': r'$\kappa_i = 2\tan(\varphi_i/2)$'}
    for name, s in eqs.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, s, fontsize=22, color=INK)
        save(fig, name)

# ------------------------------------------------------------------ 3. validation
if 'validation' in WANT:
    v = json.load(open('results/validation.json'))
    B = np.array(v['buckling'])
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.9))
    ee = np.linspace(0.001, 0.05, 100)
    el = np.array([theory.elastica_clamped(e) for e in ee])
    ax[0].plot(ee * 100, el[:, 0], color=INK, lw=2, label='elastica (exact)')
    ax[0].plot(B[:, 0] * 100, B[:, 1], 'o', color=BLUE, ms=10, label='my model')
    ax[0].set_xlabel(r'End shortening, $\varepsilon$ [%]'); ax[0].set_ylabel('Arch height, $w_0/L$ [–]')
    ax[0].legend(loc='lower right'); ax[0].set_title('Buckled shape', loc='left', fontsize=18, color=DARK, fontweight='bold')
    deltas = np.array([0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
    dd = np.linspace(0.18, 0.5, 60)
    for key, c, mk in (('0.01', BLUE, 'o'), ('0.03', ORANGE, 's')):
        e_ = float(key)
        ax[1].plot(dd, [theory.point_force_offset(e_, x) for x in dd], color=c, lw=2)
        ax[1].plot(deltas, v['offset_force'][key], mk, color=c, ms=10, mfc='white', mew=2)
        ax[1].text(0.505, v['offset_force'][key][-1], fr'  $\varepsilon$ = {e_*100:.0f}%', color=c, fontsize=16, va='center')
    ax[1].plot([], [], color=INK, lw=2, label='Yan et al. (2019)'); ax[1].plot([], [], 'o', color=INK, mfc='white', mew=2, ms=10, label='my model')
    ax[1].set_xlim(0.17, 0.6); ax[1].set_ylim(0, 50)
    ax[1].set_xlabel(r'Load position, $x_F/L$ [–]'); ax[1].set_ylabel(r'Snap force, $F_{\rm cr}L^2/EI$ [–]')
    ax[1].legend(loc='upper right', ncol=1)
    ax[1].set_title('Force to snap it', loc='left', fontsize=18, color=DARK, fontweight='bold')
    fig.tight_layout(w_pad=3)
    save(fig, 'validation')

# ------------------------------------------------------------------ 4. snapshots of one closing
if 'snapshots' in WANT:
    qo, k0 = setup(eps, s_a, l_a)
    r = close(beam, qo, k0, mode='pulse', zeta=0.02, t_max=60.0 / ms, stop_when_safe=False, record=True, store_every=4)
    T = np.array([t for t, _ in r['shapes']]) * ms
    H = r['hist']; th = H[:, 0] * ms
    t_off = r['t_off'] * ms
    after = th > t_off
    t_pk = th[after][np.argmax(H[after, 4])]
    frames = ((0.0, 'open'), (0.45 * t_off, 'actuator on'), (0.75 * t_off, 'snapping through'),
              (t_off, 'closed, actuator off'), (12.0, 'still ringing'), (59.0, 'settled'))
    patch = beam.patch_weights(s_a, l_a) > 0
    VS = 2.0
    X0, Y0 = qo[0::2] / beam.L, qo[1::2] * 1e3
    fig, axs = plt.subplots(2, 3, figsize=(11.4, 4.3))
    for ax, (tq, lab) in zip(axs.flat, frames):
        q = r['shapes'][int(np.argmin(np.abs(T - tq)))][1]
        X, Y = q[0::2] / beam.L, q[1::2] * 1e3
        ax.plot(X0, VS * Y0, color=GRID, lw=1.5, ls=(0, (3, 3)))
        ax.plot(X0, -VS * Y0, color=GRID, lw=1.5, ls=(0, (3, 3)))
        on = tq < t_off - 1e-9
        ax.plot(X, VS * Y, color=BLUE, lw=3)
        ax.plot(X[1:-1][patch], VS * Y[1:-1][patch], color=ORANGE if on else MUTED, lw=8, solid_capstyle='butt',
                alpha=1.0 if on else 0.6)
        im = beam.mid
        ax.plot(X[im], VS * Y[im], 'o', color=INK, ms=7)
        for x0 in (-0.05, 1.0):
            ax.add_patch(plt.Rectangle((x0, -6), 0.05, 12, color=GRID, lw=0))
        ax.set_title(f'{tq:.1f} ms  ·  {lab}' if tq > 0 else f'0 ms  ·  {lab}', fontsize=16, loc='left', color=INK)
        ax.set_xlim(-0.06, 1.06); ax.set_ylim(-VS * 9.5, VS * 9.5); ax.axis('off')
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, 'snapshots')
    print(f'snapshots: off {t_off:.2f} ms, strain peak after off at {t_pk:.2f} ms ({H[after, 4].max()*100:.3f}%)')

# ------------------------------------------------------------------ 5. design map at eps_min
if 'map' in WANT:
    mp = np.genfromtxt('results/map_final.csv', delimiter=',', names=True)
    sa_m, la_m = np.unique(mp['s_a']), np.unique(mp['l_a'])
    Wm = np.full((len(la_m), len(sa_m)), np.nan); Sm, SWm = Wm.copy(), np.zeros_like(Wm)
    for row in mp:
        i, j = np.searchsorted(la_m, row['l_a']), np.searchsorted(sa_m, row['s_a'])
        Wm[i, j], Sm[i, j], SWm[i, j] = row['W_act'] * 1e3, row['strain'], row['switched']
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    dsa, dla = sa_m[1] - sa_m[0], la_m[1] - la_m[0]
    A = np.where(SWm > 0, Wm, np.nan)
    pc = ax.pcolormesh(np.r_[sa_m - dsa / 2, sa_m[-1] + dsa / 2], np.r_[la_m - dla / 2, la_m[-1] + dla / 2],
                       np.ma.masked_invalid(A), cmap='Blues', norm=mc.LogNorm(vmin=np.nanmin(A), vmax=np.nanmax(A)),
                       edgecolors='white', linewidth=0.8)
    jj, ii = np.meshgrid(np.arange(len(sa_m)), np.arange(len(la_m)))
    bad = (SWm > 0) & (Sm > STRAIN_LIM)
    ax.plot(sa_m[jj[bad]], la_m[ii[bad]], 'o', color=ORANGE, ms=6, mew=0)
    ax.plot(s_a, l_a, '*', color=INK, ms=24, mew=0)
    ax.annotate('final design', (s_a, l_a), xytext=(s_a + 0.025, l_a - 0.05), fontsize=17, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85),
                arrowprops=dict(arrowstyle='-', lw=1.5, color=INK, shrinkB=10))
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.06)
    t = [x for x in (0.1, 0.2, 0.5, 1.0, 2.0) if np.nanmin(A) <= x <= np.nanmax(A)]
    cb.set_ticks(t); cb.set_ticklabels([f'{x:g}' for x in t]); cb.ax.minorticks_off()
    cb.set_label(r'Actuator work, $W_{\rm act}$ [mJ]'); cb.outline.set_linewidth(0.8)
    ax.set_xlabel('Patch position, $s_a$ [–]'); ax.set_ylabel(r'Patch length, $\ell_a$ [–]')
    ax.text(0.0, 1.03, '● strain over 1%', color=ORANGE, fontsize=16, transform=ax.transAxes)
    save(fig, 'map')

# ------------------------------------------------------------------ 6. Monte Carlo
if 'montecarlo' in WANT:
    mc_ = json.load(open('results/montecarlo.json'))['designs']
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.fill_between([0.85, STRAIN_LIM * 100], F_REQ, 0.7, color='#EAF3EA', lw=0, zorder=0)
    for name, c, mk in (('nominal', ORANGE, 'x'), ('robust', BLUE, 'o')):
        R = mc_[name]['results']
        F = np.array([q['F_hold'] for q in R]); S = np.array([q['strain'] for q in R]) * 100
        ax.plot(S, F, mk, color=c, ms=9, mew=2.0, mfc='none' if mk == 'o' else c)
    ax.axhline(F_REQ, color=INK, lw=1.5, ls='--'); ax.axvline(STRAIN_LIM * 100, color=INK, lw=1.5, ls='--')
    ax.set_xlim(0.875, 1.04); ax.set_ylim(0.43, 0.65)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.text(0.0, 1.03, 'shaded: meets all limits', color='#3D7A3D', fontsize=16, transform=ax.transAxes)
    ax.text(1.038, 0.603, '× final design\n(10.0 mm)', color=ORANGE, fontsize=16, ha='right', va='top')
    ax.text(1.038, 0.64, '○ wider strip\n(11.4 mm)', color=BLUE, fontsize=16, ha='right', va='top')
    ax.set_xlabel(r'Largest bending strain, $\epsilon_{\max}$ [%]'); ax.set_ylabel(r'Holding force, $F_{\rm hold}$ [N]')
    save(fig, 'montecarlo')
    for name in ('nominal', 'robust'):
        print(name, 'success', mc_[name]['success'])

# ------------------------------------------------------------------ 7. result 1: the ringing (two panels)
if 'ringing' in WANT:
    pv = sr['references']['previous_search']          # first-search optimum: strain counted only to t_safe
    qp, kp = setup(pv['eps'], pv['s_a'], pv['l_a'])
    rr = close(beam, qp, kp, mode='pulse', t_max=30.0 / ms, stop_when_safe=False, record=True)
    H = rr['hist']; t = H[:, 0] * ms; e = H[:, 4] * 100
    t_safe = rr['t_safe'] * ms
    ipk = int(np.argmax(e))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axvspan(t_safe, 30, color=LIGHT, lw=0)
    ax.text(t_safe + 0.6, 0.08, 'ringing after closing', fontsize=16, color=DARK, va='bottom')
    ax.plot(t, e, color=BLUE, lw=2.2)
    ax.axhline(STRAIN_LIM * 100, color=INK, lw=1.5, ls='--')
    ax.text(29.6, 1.02, 'limit 1%', ha='right', va='bottom', fontsize=16)
    ax.axvline(t_safe, color=MUTED, lw=1.5, ls=':')
    ax.text(t_safe - 0.4, 0.08, 'closed', ha='right', va='bottom', fontsize=16, color=MUTED)
    ax.plot(t[ipk], e[ipk], 'o', color=ORANGE, ms=11, zorder=5)
    ax.annotate(f'peak {e[ipk]:.2f}%,\n{t[ipk]-t_safe:.0f} ms after closing', (t[ipk], e[ipk]),
                xytext=(t[ipk] + 2.0, 1.30), fontsize=16, color=ORANGE, va='center',
                arrowprops=dict(arrowstyle='-', lw=1.5, color=ORANGE, shrinkA=2, shrinkB=7))
    ax.set_xlim(0, 30); ax.set_ylim(0, 1.45)
    ax.set_xlabel('Time after the command, $t$ [ms]'); ax.set_ylabel('Max. strain, $\\epsilon$ [%]')
    save(fig, 'r1_strain')
    qo, k0 = setup(eps, s_a, l_a)                      # final design: held vs switched off
    res = {m: close(beam, qo, k0, mode=m, zeta=0.02, t_max=3.0, stop_when_safe=False, record=True) for m in ('hold', 'pulse')}
    toff = res['pulse']['t_off'] * ms
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(0, color=GRID, lw=1.2)
    ax.axvline(toff, color=MUTED, lw=1.5, ls=':')
    ax.text(toff + 2, 1.22, f'actuator off, {toff:.1f} ms', fontsize=16, color=MUTED, va='center')
    for m, c in (('hold', ORANGE), ('pulse', BLUE)):
        h = res[m]['hist']; ax.plot(h[:, 0] * ms, h[:, 1], color=c, lw=2.2)
    ax.text(140, 0.62, 'command held:\nstill ringing', color=ORANGE, fontsize=16, ha='right', va='center')
    ax.text(140, -1.3, 'switched off at end of stroke: settles', color=BLUE, fontsize=16, ha='right', va='center')
    ax.set_xlim(0, 141); ax.set_ylim(-1.45, 1.35); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel('Time after the command, $t$ [ms]'); ax.set_ylabel('Midpoint, $w/w_0$ [–]')
    save(fig, 'r1_midpoint')
