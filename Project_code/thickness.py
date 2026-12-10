"""
thickness.py -- effect of the strip thickness on the design (final report, Section IV-H).

    python thickness.py            (about 55 minutes on 2 cores)
    python thickness.py actuator   (only the stiffness budget, from results/thickness.json; ~3 min)
    python thickness.py figure     (redraw the figure)
    -> results/thickness_maps.csv, results/thickness.json, results/thickness.txt,
       results/thickness_actuator.json, results/thickness_actuator.txt,
       figures/final_thickness.pdf/png

The span, width, modulus and density stay as in the rest of the project; only the
thickness h changes.  For each h the force requirement fixes the end shortening
(eps_min, design.eps_for_holding), and the closing is evaluated at eps_min on a grid of
patch positions and lengths (N = 40, design.evaluate_final), as in the final search but
with a coarser grid over a wider range of s_a.  Reported for each h: eps_min, the arch
height w0 of the open state (the opening of the gripper), the energy barrier, the patch
with the least work that meets every requirement, and the patch with the least work when
the strain limit is ignored.  No Nelder-Mead refinement and no N = 80 check here.
Then the best patch of each thickness is run again with stiffened patches (factor
1 + alpha under both patches, as in cycle.py) to find the stiffness budget alpha* at which
the strain reaches the limit, and the least free strain that a bonded active layer needs
(actuator.py): a stiff layer with E_a/E = 20 (about NiTi on a 3 GPa polymer) and a compliant
layer with E_a/E = 1e-3 (about a dielectric elastomer).
MAE 263F (Fall 2026), Yuyang Liu.
"""
import json
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from beam import Beam
from design import (eps_for_holding, open_state, evaluate_final, feasible_final, COLS_FINAL,
                    F_REQ, T_MAX, STRAIN_LIM, DELTA)
from closing import barrier_energy
from actuator import least_strain

H_LIST = [0.40e-3, 0.45e-3, 0.50e-3, 0.55e-3, 0.60e-3, 0.70e-3, 0.80e-3]   # strip thickness [m]
SA = np.round(np.arange(0.20, 0.4001, 0.02), 3)        # 11 patch positions
LA = np.round(np.arange(0.10, 0.3001, 0.02), 3)        # 11 patch lengths
ALPHAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]                # patch stiffness factors for the budget
STIFF, SOFT = 20.0, 1e-3                                # modulus ratios E_a/E of the two layers


def _job(args):
    h, eps, s_a, l_a = args
    return evaluate_final(Beam(N=40, h=h), eps, s_a, l_a)


def run(resume=False):
    t0 = time.time()
    info = []
    for h in H_LIST:
        b = Beam(N=40, h=h)
        eps = eps_for_holding(b, F_REQ * (1 + 1e-5))
        qo = open_state(b, eps)
        info.append(dict(h=h, eps_min=eps, w0=b.ymid(qo), barrier=barrier_energy(b, qo), t_star=b.tstar))
        print(f'h = {h*1e3:.2f} mm: eps_min = {eps*100:.4f}%, w0 = {b.ymid(qo)*1e3:.2f} mm, '
              f'barrier = {info[-1]["barrier"]*1e3:.3f} mJ  [{time.time() - t0:.0f} s]', flush=True)
    jobs = [(d['h'], d['eps_min'], s, l) for d in info for l in LA for s in SA]
    rows = []
    if resume and os.path.exists('results/thickness_maps.csv'):      # keep designs already computed
        old = np.genfromtxt('results/thickness_maps.csv', delimiter=',', skip_header=1, ndmin=2)
        rows = [list(r) for r in old]
        done = {(round(r[0] * 1e6), round(r[2], 3), round(r[3], 3)) for r in old}
        jobs = [j for j in jobs if (round(j[0] * 1e6), round(j[2], 3), round(j[3], 3)) not in done]
        print(f'resuming: {len(rows)} designs kept, {len(jobs)} to go', flush=True)
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap(_job, jobs, chunksize=2)):
            rows.append([jobs[i][0]] + [r[c] for c in COLS_FINAL])
            if (i + 1) % 60 == 0 or i + 1 == len(jobs):
                print(f'{i + 1}/{len(jobs)} designs  [{time.time() - t0:.0f} s]', flush=True)
                np.savetxt('results/thickness_maps.csv', np.array(rows), delimiter=',',
                           header=','.join(['h'] + COLS_FINAL), comments='')
    summarize(info, rows)
    actuator_budget()
    print(f'total {time.time() - t0:.0f} s')


def summarize(info, rows):
    cols = ['h'] + COLS_FINAL
    out = []
    lines = [f'F_req = {F_REQ} N, t_max = {T_MAX*1e3:.0f} ms, strain limit = {STRAIN_LIM*100:.0f}%; '
             f'grid s_a = {SA[0]}-{SA[-1]} (step 0.02), l_a = {LA[0]}-{LA[-1]} (step 0.02), N = 40',
             '  h    eps_min   w0    barrier | feasible | least work, all requirements      | least work, strain ignored',
             ' [mm]    [%]    [mm]    [mJ]   |  of 121  | s_a   l_a   W[mJ] strain[%] t[ms] | s_a   l_a   W[mJ] strain[%]']
    for d in info:
        R = [dict(zip(cols, r)) for r in rows if np.isclose(r[0], d['h'])]
        sw = [r for r in R if r['switched'] > 0 and np.isfinite(r['t_close']) and r['t_close'] <= T_MAX]
        feas = [r for r in R if feasible_final(r)]
        best = min(feas, key=lambda r: r['W_act']) if feas else None
        free = min(sw, key=lambda r: r['W_act']) if sw else None
        out.append(dict(d, n=len(R), n_feasible=len(feas), best=best, least_work_any_strain=free,
                        min_strain=min(r['strain'] for r in sw) if sw else None))
        b = (f'{best["s_a"]:.2f}  {best["l_a"]:.2f}  {best["W_act"]*1e3:.3f}  {best["strain"]*100:.3f}  '
             f'{best["t_close"]*1e3:5.2f}') if best else f'none (smallest strain {out[-1]["min_strain"]*100:.3f}%)'
        f = (f'{free["s_a"]:.2f}  {free["l_a"]:.2f}  {free["W_act"]*1e3:.3f}  {free["strain"]*100:.3f}') if free else '-'
        lines.append(f'{d["h"]*1e3:.2f}  {d["eps_min"]*100:7.4f}  {d["w0"]*1e3:5.2f}  {d["barrier"]*1e3:6.3f}  |'
                     f'   {len(feas):3d}    | {b} | {f}')
    print('\n'.join(lines))
    with open('results/thickness.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(dict(F_req=F_REQ, t_max=T_MAX, strain_lim=STRAIN_LIM, s_a=SA.tolist(), l_a=LA.tolist(),
                   thickness=out), open('results/thickness.json', 'w'), indent=1, default=float)


def _alpha_job(args):
    h, eps, s_a, l_a, a = args
    b = Beam(N=40, h=h)
    b.add_patch_stiffness([(s_a, l_a), (1 - s_a, l_a)], a)
    r = evaluate_final(b, eps, s_a, l_a)
    return dict(h=h, alpha=a, kcrit=r['kcrit'], strain=r['strain'], t_close=r['t_close'], switched=r['switched'],
                F_hold=r['F_hold'])


def actuator_budget():
    """Stiffness budget alpha* and least free strain of an active layer, best patch of each h."""
    th = json.load(open('results/thickness.json'))['thickness']
    rows = [t for t in th if t['best'] is not None]
    jobs = [(t['h'], t['eps_min'], t['best']['s_a'], t['best']['l_a'], a) for t in rows for a in ALPHAS]
    with Pool(2) as pool:
        res = pool.map(_alpha_job, jobs)
    L = Beam().L
    out = []
    lines = ['stiffness budget alpha* (strain reaches the limit) and least free strain of a bonded layer,',
             'best patch of each thickness (patch stiffness under both patches, as in cycle.py)',
             '(<= : the strain limit was not reached for alpha <= 2, so alpha* is a lower bound and the strain an upper bound)',
             '  h     s_a   l_a   strain at   alpha*   kbar h/2   least free strain [%]',
             ' [mm]               alpha=0               [%]       thin limit  E_a/E = 20  E_a/E = 1e-3']
    for t in rows:
        R = [r for r in res if np.isclose(r['h'], t['h'])]
        al = np.array([r['alpha'] for r in R])
        st = np.array([r['strain'] for r in R])
        kc = np.array([r['kcrit'] for r in R])
        over = np.where(st > STRAIN_LIM)[0]
        if len(over):
            i = over[0]
            a_star = al[i - 1] + (STRAIN_LIM - st[i - 1]) * (al[i] - al[i - 1]) / (st[i] - st[i - 1])
        else:
            a_star = al[-1]                      # limit not reached in the scan: a lower bound
        h = t['h']

        def kbar_of_alpha(a, al=al, kc=kc):
            return (1 + DELTA) * np.interp(a, al, kc) / L
        p = a_star / (3 - a_star)
        e_thin = kbar_of_alpha(a_star) * h * (1 + 4 * p) / (6 * p)     # limit of a thin layer
        e_stiff = least_strain(STIFF, a_star, kbar_of_alpha, h)[0]
        e_soft = least_strain(SOFT, a_star, kbar_of_alpha, h)[0]
        out.append(dict(h=h, s_a=t['best']['s_a'], l_a=t['best']['l_a'], strain0=st[0], alpha_star=a_star,
                        limit_reached=bool(len(over)), kbar=kbar_of_alpha(0.0), eps_thin=e_thin, eps_stiff=e_stiff,
                        eps_soft=e_soft, scan=R))
        b = '' if len(over) else '<='
        lines.append(f'{h*1e3:.2f}   {t["best"]["s_a"]:.2f}  {t["best"]["l_a"]:.2f}   {st[0]*100:.3f} %   '
                     f'{"" if len(over) else ">"}{a_star:.3f}    {kbar_of_alpha(0.0)*h/2*100:.3f}      '
                     f'{b}{e_thin*100:6.2f}     {b}{e_stiff*100:6.2f}     {b}{e_soft*100:6.2f}')
    print('\n'.join(lines))
    with open('results/thickness_actuator.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(out, open('results/thickness_actuator.json', 'w'), indent=1, default=float)


def plot():
    from plotstyle import plt, save, BLUE, ORANGE, INK, MUTED
    d = json.load(open('results/thickness.json'))['thickness']
    act = {round(a['h'] * 1e6): a for a in json.load(open('results/thickness_actuator.json'))}
    h = np.array([t['h'] for t in d]) * 1e3
    ok = np.array([t['best'] is not None for t in d])
    best = [t['best'] for t in d if t['best'] is not None]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15))
    lo = h.min() - 0.03

    def shade(a, ytxt):
        if (~ok).any():
            edge = 0.5 * (h[~ok].max() + h[ok].min())
            a.axvspan(lo, edge, color=MUTED, alpha=0.15, lw=0)
            a.text(lo + 0.008, ytxt, 'no feasible\npatch', fontsize=6.5, color=INK, va='top')

    # (a) where the best patch sits
    a = ax[0]
    a.plot(h[ok], [b['s_a'] for b in best], 'o-', color=BLUE, label=r'position $s_a$')
    a.plot(h[ok], [b['l_a'] for b in best], 's--', color=ORANGE, label=r'length $\ell_a$')
    shade(a, 0.39)
    a.set_xlim(lo, h.max() + 0.03)
    a.set_ylim(0.0, 0.40)
    a.set_xlabel('Strip thickness, $h$ [mm]')
    a.set_ylabel(r'Best patch, $s_a$ and $\ell_a$ [$L$]')
    a.legend(loc='lower right', handlelength=1.8)
    a.set_title('(a)', loc='left')
    # (b) the trade-off: opening of the gripper against actuator work
    b = ax[1]
    w0 = np.array([t['w0'] for t in d]) * 1e3
    W = np.array([t['best']['W_act'] * 1e3 if t['best'] else np.nan for t in d])
    b.plot(w0[ok], W[ok], 'o-', color=BLUE)
    for x, y, hh in zip(w0[ok], W[ok], h[ok]):
        off, ha = {0.7: ((4, -7), 'left'), 0.8: ((-4, 3), 'right')}.get(round(hh, 2), ((4, 1), 'left'))
        b.annotate(f'{hh:.2f} mm', (x, y), xytext=off, textcoords='offset points', fontsize=6.5, color=INK, ha=ha)
    b.set_xlim(0, w0[ok].max() * 1.35)
    b.set_ylim(0, np.nanmax(W) * 1.2)
    b.set_xlabel('Opening (arch height), $w_0$ [mm]')
    b.set_ylabel(r'Least actuator work, $W_{\rm act}$ [mJ]')
    b.set_title('(b)', loc='left')
    # (c) free strain that a bonded active layer needs; open markers: upper bounds
    c = ax[2]
    keys = sorted(act)
    hh = np.array([k / 1e3 for k in keys])
    bound = np.array([not act[k]['limit_reached'] for k in keys])
    for key, color, mk, ls, lab_, up in (('eps_stiff', BLUE, 'o', '-', r'stiff, $E_a/E=20$', 1.6),
                                          ('eps_soft', ORANGE, 's', '--', r'compliant, $E_a/E=10^{-3}$', 2.0)):
        y = np.array([act[k][key] for k in keys]) * 100
        c.plot(hh, y, ls, color=color, label=lab_)
        c.plot(hh[~bound], y[~bound], mk, color=color, ms=4)
        c.plot(hh[bound], y[bound], mk, mfc='white', mec=color, ms=4)
        c.text(hh[-1] + 0.01, y[-1] * up, lab_, fontsize=6.5, color=INK, ha='right', va='bottom')
    fa = json.load(open('results/actuator.json'))
    e_final = np.interp(np.log10(STIFF), np.log10(fa['n_grid']), fa['curve']['budget']['eps_a']) * 100
    c.plot([0.5], [e_final], '*', color=INK, ms=7, zorder=5)
    c.annotate('final\ndesign', (0.5, e_final), xytext=(-6, 0), textcoords='offset points', fontsize=6.5,
               color=INK, va='center', ha='right', linespacing=0.95)
    shade(c, 1.3)
    c.set_yscale('log')
    c.set_xlim(lo, h.max() + 0.03)
    c.set_ylim(0.5, 100)
    c.set_xlabel('Strip thickness, $h$ [mm]')
    c.set_ylabel(r'Least free strain, $\epsilon_a$ [%]')
    c.set_title('(c)', loc='left')
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, 'final_thickness')

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'figure':
        plot()
    elif len(sys.argv) > 1 and sys.argv[1] == 'resume':
        run(resume=True)
        plot()
    elif len(sys.argv) > 1 and sys.argv[1] == 'actuator':
        actuator_budget()
        plot()
    else:
        run()
        plot()
