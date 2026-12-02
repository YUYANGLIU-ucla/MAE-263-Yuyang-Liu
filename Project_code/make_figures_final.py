"""
make_figures_final.py -- design figures for the final report, from results/grid_final.csv,
results/grid.csv (midterm), results/map_final.csv and results/search_final.json.
    python make_figures_final.py          (about 2 minutes)
MAE 263F (Fall 2026), Yuyang Liu.
"""
import json
import numpy as np
import matplotlib.colors as mc
from beam import Beam
from snap import buckle, trigger
from closing import close
from design import F_REQ, T_MAX, STRAIN_LIM, DELTA, COLS_FINAL
from plotstyle import plt, save, BLUE, ORANGE, AQUA, INK, MUTED, BLUES

def plain_log_ticks(axis, lo, hi):
    """Readable ticks (0.1, 0.2, 0.5, 1, 2, 5, ...) on a log-scaled axis or colour bar."""
    t = [m * 10.0**k for k in range(-3, 4) for m in (1, 2, 5) if lo <= m * 10.0**k <= hi]
    axis.set_ticks(t)
    axis.set_ticklabels([f'{v:g}' for v in t])
    axis.set_ticks([], minor=True)


g = np.genfromtxt('results/grid_final.csv', delimiter=',', names=True)
gm = np.genfromtxt('results/grid.csv', delimiter=',', names=True)
sr = json.load(open('results/search_final.json'))
eps_list = np.unique(g['eps'])
beam = Beam(N=40)
ms = beam.tstar * 1e3


def table(G, l_a, name):
    m = G[np.isclose(G['l_a'], l_a)]
    sa = np.unique(m['s_a'])
    A = np.full((len(eps_list), len(sa)), np.nan)
    for r in m:
        A[np.searchsorted(eps_list, r['eps']), np.searchsorted(sa, r['s_a'])] = r[name]
    return sa, A


# ------------------------------------------------------------ maps (l_a = 0.2)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15))
_, SW = table(g, 0.2, 'switched')
_, ST = table(g, 0.2, 'strain')
for k, (ax, (name, scale, label, log_)) in enumerate(zip(axes, (('W_act', 1e3, r'Actuator work, $W_{\rm act}$ [mJ]', True),
                                                   ('strain', 100, r'Largest strain, $\epsilon_{\max}$ [%]', False),
                                                   ('t_close', 1e3, r'Closing time, $t_{\rm close}$ [ms]', False)))):
    sa, A = table(g, 0.2, name)
    A = np.where(SW > 0, A * scale, np.nan)
    norm = mc.LogNorm(vmin=np.nanmin(A), vmax=np.nanmax(A)) if log_ else None
    x_edges = np.concatenate([sa - 0.0125, [sa[-1] + 0.0125]])
    y_edges = np.arange(len(eps_list) + 1)
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#dddddd')
    pc = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(A), cmap=cmap, norm=norm, edgecolors='white', linewidth=0.3)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if not SW[i, j] > 0:
                ax.text(sa[j], i + 0.5, r'$\times$', ha='center', va='center', color=INK, fontsize=7)
            elif ST[i, j] > STRAIN_LIM:
                ax.plot(sa[j], i + 0.5, '.', color=ORANGE, ms=3)
    ax.set_yticks(np.arange(len(eps_list)) + 0.5)
    ax.set_yticklabels([f'{e*100:g}' for e in eps_list])
    ax.set_xlabel('Patch position, $s_a$ [–]')
    ax.set_ylabel(r'End shortening, $\varepsilon$ [%]')
    ax.set_title('(' + 'abc'[k] + ')', loc='left', fontsize=8)
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.06)
    cb.set_label(label, fontsize=7)
    if log_:
        plain_log_ticks(cb.ax.yaxis, np.nanmin(A), np.nanmax(A))
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.4)
fig.tight_layout(w_pad=0.8)
save(fig, 'final_maps')

# ------------------------------------------------------------ strain: ramp vs closing action
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.0))
e0 = 0.015
for l_a, c, mk, ls in ((0.1, BLUE, 'o', '-'), (0.2, ORANGE, 's', '--'), (0.3, AQUA, '^', ':')):
    m = g[np.isclose(g['l_a'], l_a) & np.isclose(g['eps'], e0)]
    sw = m['switched'] > 0
    ax[0].plot(m['s_a'], np.where(sw, m['strain_ramp'] * 100, np.nan), color=c, marker=mk, ls=ls, ms=3,
               label=rf'$\ell_a={l_a}$')
    ax[1].plot(m['s_a'], np.where(sw, m['strain'] * 100, np.nan), color=c, marker=mk, ls=ls, ms=3,
               label=rf'$\ell_a={l_a}$')
for a in ax:
    a.axhline(STRAIN_LIM * 100, color=INK, lw=0.7, ls='--')
    a.set_xlabel('Patch position, $s_a$ [–]')
    a.set_ylim(0.3, 2.45)
ax[0].set_ylabel(r'Largest bending strain, $\epsilon_{\max}$ [%]')
ax[0].set_title('(a) quasi-static ramp', loc='left', fontsize=8)
ax[1].set_title('(b) closing action', loc='left', fontsize=8)
h, lab = ax[0].get_legend_handles_labels()
fig.legend(h, lab, loc='upper center', ncol=3, fontsize=7, handlelength=2.0, columnspacing=1.2,
           bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
save(fig, 'final_strain')

# ------------------------------------------------------------ trade-off: midterm vs final constraints
def least_work(G, strain_col, time_col, final):
    out = []
    for e in eps_list:
        m = G[np.isclose(G['eps'], e) & (G['switched'] > 0)]
        if final:
            ok = np.isfinite(m['t_close']) & (m['t_close'] <= T_MAX) & (m['strain'] <= STRAIN_LIM)
        else:
            ok = np.isfinite(m['t_snap']) & (m['t_snap'] <= T_MAX) & (m['strain'] <= STRAIN_LIM)
        out.append((m['F_hold'][0] if len(m) else np.nan, np.min(m['W_act'][ok]) if ok.any() else np.nan))
    return np.array(out)


tm = least_work(gm, 'strain', 't_snap', False)
tf = least_work(g, 'strain', 't_close', True)
fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.1))
ax.semilogy(tm[:, 0], tm[:, 1] * 1e3, 's--', color=MUTED, ms=3.5, label='midterm: strain of the ramp only')
ax.semilogy(tf[:, 0], tf[:, 1] * 1e3, 'o-', color=BLUE, ms=3.5, label='final: strain of the closing action')
f40 = sr['final_N40']
ax.semilogy(f40['F_hold'], f40['W_act'] * 1e3, '*', color=ORANGE, ms=9, label='final optimum')
ax.axvline(F_REQ, color=INK, lw=0.6, ls=':')
ax.set_xlabel(r'Holding force, $F_{\rm hold}$ [N]'); ax.set_ylabel(r'Least actuator work, $W_{\rm act}$ [mJ]')
plain_log_ticks(ax.yaxis, 0.04, 3.0)
ax.legend(loc='upper left', fontsize=7)
fig.tight_layout()
save(fig, 'final_tradeoff')

# ------------------------------------------------------------ the final design: pulse closing
eps, s_a, l_a = sr['x']
qo = buckle(beam, eps)[0]
trs = [trigger(beam, qo, s_a, l_a, sign=s) for s in (+1.0, -1.0)]
tr = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + DELTA) * tr['kcrit'] / beam.L)
rp = close(beam, qo, k0, mode='pulse', t_max=3.0, stop_when_safe=False, record=True, store_every=20)
w0 = beam.ymid(qo)
t_end = rp['t_end_stroke'] * ms
fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.4), gridspec_kw={'height_ratios': [1, 0.95]})
tt = np.array([t for t, _ in rp['shapes']]) * ms
times = np.linspace(0, t_end, 6)
ax[0].plot(qo[0::2] / beam.L, qo[1::2] * 1e3, color=BLUES[0], lw=1.4, label='0 ms')
for c, tq in zip(BLUES[1:], times[1:]):
    i_ = int(np.argmin(np.abs(tt - tq)))
    q = rp['shapes'][i_][1]
    ax[0].plot(q[0::2] / beam.L, q[1::2] * 1e3, color=c, lw=1.4, label=f'{tt[i_]:.1f} ms')
ax[0].plot(qo[0::2] / beam.L, -qo[1::2] * 1e3, color=INK, lw=1.0, ls='--', label='closed state')
wts = beam.patch_weights(s_a, l_a) > 0
ax[0].plot(qo[0::2][1:-1][wts] / beam.L, qo[1::2][1:-1][wts] * 1e3 + 0.9, color=ORANGE, lw=2.5)
ax[0].set_xlabel('Position, $x/L$ [–]', labelpad=1); ax[0].set_ylabel('Height, $y$ [mm]')
ax[0].set_ylim(-1.3 * w0 * 1e3, 2.35 * w0 * 1e3)
ax[0].legend(loc='upper center', ncol=4, fontsize=7, handlelength=1.5, columnspacing=0.8, labelspacing=0.2,
             bbox_to_anchor=(0.5, 1.02))
ax[0].set_title('(a)', loc='left', fontsize=8)
for zeta, c, ls in ((0.02, BLUE, '-'), (0.1, ORANGE, '--')):
    r = close(beam, qo, k0, mode='pulse', zeta=zeta, t_max=3.0, stop_when_safe=False, record=True)
    ax[1].plot(r['hist'][:, 0] * ms, r['hist'][:, 1], color=c, ls=ls, lw=1.0,
               label=rf'$\zeta={zeta:g}$, settled after {r["t_settle"]*ms:.0f} ms')
ax[1].axhline(0, color=MUTED, lw=0.5)
ax[1].axvline(t_end, color=MUTED, lw=0.6, ls=':')
ax[1].set_xlabel('Time, $t$ [ms]'); ax[1].set_ylabel('Midpoint height, $w/w_0$ [–]')
ax[1].set_ylim(-1.5, 1.5)
ax[1].legend(loc='upper right', fontsize=7)
ax[1].set_title('(b)', loc='left', fontsize=8)
fig.tight_layout(h_pad=0.7)
save(fig, 'final_optimum')

# ------------------------------------------------------------ map at eps_min (final search)
mp = np.genfromtxt('results/map_final.csv', delimiter=',', names=True)
sa_m, la_m = np.unique(mp['s_a']), np.unique(mp['l_a'])
Wm = np.full((len(la_m), len(sa_m)), np.nan)
Sm, Tm, SWm = Wm.copy(), Wm.copy(), np.zeros_like(Wm)
for r in mp:
    i, j = np.searchsorted(la_m, r['l_a']), np.searchsorted(sa_m, r['s_a'])
    Wm[i, j], Sm[i, j], Tm[i, j], SWm[i, j] = r['W_act'] * 1e3, r['strain'], r['t_close'], r['switched']
fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.45))
cmap = plt.get_cmap('Blues').copy()
cmap.set_bad('#dddddd')
dsa, dla = sa_m[1] - sa_m[0], la_m[1] - la_m[0]
A = np.where(SWm > 0, Wm, np.nan)
pc = ax.pcolormesh(np.r_[sa_m - dsa / 2, sa_m[-1] + dsa / 2], np.r_[la_m - dla / 2, la_m[-1] + dla / 2],
                   np.ma.masked_invalid(A), cmap=cmap, norm=mc.LogNorm(vmin=np.nanmin(A), vmax=np.nanmax(A)),
                   edgecolors='white', linewidth=0.3)
jj, ii = np.meshgrid(np.arange(len(sa_m)), np.arange(len(la_m)))
bad = (SWm > 0) & ((Sm > STRAIN_LIM) | (Tm > T_MAX))
ax.plot(sa_m[jj[bad]], la_m[ii[bad]], 'o', color=ORANGE, ms=2.5, mew=0, label='strain over the limit')
ax.plot(sr['x'][1], sr['x'][2], '*', color=INK, ms=8, mew=0, label='optimum')
cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.06)
cb.set_label(r'Actuator work, $W_{\rm act}$ [mJ]')
plain_log_ticks(cb.ax.yaxis, np.nanmin(A), np.nanmax(A))
cb.ax.tick_params(labelsize=7, length=2, which='both')
cb.outline.set_linewidth(0.4)
ax.set_xlabel('Patch position, $s_a$ [–]'); ax.set_ylabel(r'Patch length, $\ell_a$ [–]')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout()
save(fig, 'final_map_eps_min')

# ------------------------------------------------------------ strain history: why the ringing matters
prev = sr.get('references', {}).get('previous_search')
if prev is not None:
    e_p, s_p, l_p = prev['eps'], prev['s_a'], prev['l_a']
    qo_p = buckle(beam, e_p)[0]
    trs = [trigger(beam, qo_p, s_p, l_p, sign=s) for s in (+1.0, -1.0)]
    tr_p = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
    k0_p = beam.kappa0(s_p, l_p, tr_p['sign'] * (1 + DELTA) * tr_p['kcrit'] / beam.L)
    rr = close(beam, qo_p, k0_p, mode='pulse', t_max=30.0 / ms, stop_when_safe=False, record=True)   # first 30 ms
    H = rr['hist']
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.2))
    ax.plot(H[:, 0] * ms, H[:, 4] * 100, color=BLUE, lw=1.0)
    ax.axhline(STRAIN_LIM * 100, color=INK, lw=0.7, ls='--')
    ax.text(29.7, STRAIN_LIM * 100 + 0.02, 'strain limit', fontsize=7, color=INK, ha='right', va='bottom')
    for t_, lab, dx, ha in ((rr['t_off'], 'switch-off', -0.3, 'right'),
                            (rr['t_safe'], 'closed state\nguaranteed', 0.3, 'left')):
        ax.axvline(t_ * ms, color=MUTED, lw=0.7, ls=':')
        ax.text(t_ * ms + dx, 0.08, lab, fontsize=7, color=INK, va='bottom', ha=ha)
    i_pk = int(np.argmax(H[:, 4]))
    ax.plot(H[i_pk, 0] * ms, H[i_pk, 4] * 100, 'o', color=ORANGE, ms=4)
    ax.annotate(f'{H[i_pk, 4]*100:.2f}% at {H[i_pk, 0]*ms:.1f} ms', (H[i_pk, 0] * ms, H[i_pk, 4] * 100),
                xytext=(8, 2), textcoords='offset points', fontsize=7, color=INK, va='center')
    ax.set_xlim(0, max(30.0, H[-1, 0] * ms)); ax.set_ylim(0, 1.25)
    ax.set_xlabel('Time after the command, $t$ [ms]'); ax.set_ylabel(r'Max. strain, $\epsilon(t)$ [%]')
    fig.tight_layout()
    save(fig, 'final_ringing')
print('final figures written')
