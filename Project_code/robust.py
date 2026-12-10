"""
robust.py -- robustness of the final design to manufacturing and actuation errors, and a
robust re-design.   MAE 263F (Fall 2026), Yuyang Liu.

    python robust.py search      (about 20 minutes; run after `python design.py search_final`)
    python robust.py montecarlo  (about 10 minutes)
    python robust.py check80     (about 1 minute): worst corners of the robust design at N = 80
    -> results/robust.json, results/robust.txt, results/robust_map_R1.csv,
       results/montecarlo.json, figures/robust_montecarlo.pdf/png, results/robust_N80.txt/json

Uncertainties (independent, bounded):
    end shortening        eps' = eps (1 + e_eps),        |e_eps| <= 5 %
    patch position        s_a' = s_a + e_s,              |e_s|   <= 0.01  (1 mm)
    actuator curvature    actual = commanded (1 + e_k),  |e_k|   <= 5 %
    Young's modulus       E' = E (1 + e_E),              |e_E|   <= 10 %
The modulus (like the width b) only scales the problem: forces and work scale with E b,
times and strains do not change (stiffness and mass scale together, or the mass does not
change and times scale with (1 + e_E)^(-1/2)).  So it needs no simulation: forces and work
are scaled, and times are divided by sqrt(1 + e_E).  A thickness error is not a pure
scaling (strain is proportional to h) and is not included.

The command is fixed in absolute terms when the gripper is built:
    commanded curvature = (1 + delta) kcrit(nominal design) / L,   delta = 0.1.
Worst-case requirements (all corners of the box of e_eps, e_s, e_k; e_E at its worst):
    R1 holding   F_hold(eps (1 - 0.05)) (1 - 0.10) >= F_req
    R2 switching the energy criterion guarantees the closed state in every corner
                 (dynamic simulation; a quasi-static margin is reported for information)
    R3 strain    largest bending strain over the closing action <= limit
    R4 time      closing time / sqrt(1 - 0.10) <= T_max
R1 can be met in two ways: (A) a larger end shortening, eps_R = eps_F / (1 - 0.05) with
F_hold(eps_F) = F_req / (1 - 0.10); (B) a wider strip, b/b0 = F_req / F_wc(eps), which
changes neither the strain nor the times.  The search checks (A) and, for (B), screens
the nominal map of the final search (results/map_final.csv) for designs with a strain
margin and evaluates them under uncertainty.
"""
import json
import sys
import time
from multiprocessing import Pool
import numpy as np
from beam import Beam
from snap import trigger
from closing import close, ZETA, T_RING
from design import (F_REQ, T_MAX, STRAIN_LIM, DELTA, COLS_FINAL, holding, open_state, eps_for_holding,
                    evaluate_final, feasible_final)

E_EPS, E_S, E_K, E_E = 0.05, 0.01, 0.05, 0.10
SWITCH_MARGIN = 1.05          # quasi-static margin reported for information: k_act >= 1.05 kcrit(corner)
SCREEN_STRAIN = (0.95, 0.90)  # (B): nominal strain margins tried in turn (fraction of the limit)
N_SCREEN = 12                 # (B): candidates evaluated per margin


def scenario(beam, eps, s_a, l_a, sign, k_cmd_L, e_eps, e_s, e_k, dt_frac=1 / 4000):
    """One realization (modulus nominal): trigger, work, closing with the actual curvature."""
    eps2, s2 = eps * (1 + e_eps), s_a + e_s
    qo = open_state(beam, eps2)
    tr = trigger(beam, qo, s2, l_a, sign=sign)
    out = dict(e=[e_eps, e_s, e_k], eps=eps2, s_a=s2, F_hold=holding(beam, eps2), kcrit=np.nan, W_act=np.nan,
               strain=np.nan, t_close=np.nan, switched=0.0, k_act=k_cmd_L * (1 + e_k))
    if tr['kcrit'] is not None:
        out.update(kcrit=tr['kcrit'], W_act=tr['W_act'])
    k0 = beam.kappa0(s2, l_a, sign * out['k_act'] / beam.L)
    r = close(beam, qo, k0, mode='pulse', zeta=ZETA, dt_frac=dt_frac, t_max=1.5 + T_RING, stop_when_safe=True)
    out['strain'] = max(tr['strain'] if tr['kcrit'] is not None else 0.0, r['peak_strain'])
    if r['t_end_stroke'] is not None:
        out['t_close'] = r['t_end_stroke'] * beam.tstar
    out['switched'] = float(r['t_safe'] is not None and r['t_safe'] <= 1.5)
    return out


def _scen_job(args):
    return scenario(Beam(N=40), *args)


def robust_eval(beam, eps, s_a, l_a, delta=DELTA, pool=None):
    """
    Worst-case performance of a design with the command (1 + delta) kcrit(nominal).
    Ten closings: the four corners of (e_eps, e_s) and the nominal point, each at e_k = -5 % and +5 %.
    Returns the worst-case quantities, the width factor b/b0 that R1 needs, and all runs.
    """
    qo = open_state(beam, eps)
    trs = [t for t in (trigger(beam, qo, s_a, l_a, sign=s) for s in (+1.0, -1.0)) if t['kcrit'] is not None]
    res = dict(eps=eps, s_a=s_a, l_a=l_a, ok=False, feasible=False)
    if not trs:
        return res
    tr = min(trs, key=lambda t: t['W_act'])
    sign, k_nom = tr['sign'], tr['kcrit']
    corners = [(de, ds) for de in (-E_EPS, E_EPS) for ds in (-E_S, E_S)]
    ktr = []
    for de, ds in corners:
        t_ = trigger(beam, open_state(beam, eps * (1 + de)), s_a + ds, l_a, sign=sign)
        ktr.append(np.inf if t_['kcrit'] is None else t_['kcrit'])
    d_static = SWITCH_MARGIN * max(ktr + [k_nom]) / ((1 - E_K) * k_nom) - 1
    k_cmd = (1 + delta) * k_nom
    args = [(eps, s_a, l_a, sign, k_cmd, de, ds, dk) for de, ds in corners + [(0.0, 0.0)] for dk in (-E_K, E_K)]
    runs = pool.map(_scen_job, args) if pool is not None else [scenario(beam, *a) for a in args]
    sw = all(r['switched'] > 0 for r in runs)
    strain_wc = max(r['strain'] for r in runs)
    t_wc = max(r['t_close'] for r in runs) / np.sqrt(1 - E_E) if sw else np.nan
    W_wc = np.nanmax([r['W_act'] for r in runs]) * (1 + E_E)
    F_wc = min(r['F_hold'] for r in runs) * (1 - E_E)
    width = F_REQ / F_wc
    res.update(ok=sw, sign=sign, kcrit=k_nom, delta=delta, k_cmd=k_cmd, corner_kcrit=ktr,
               delta_static=d_static, W_nom=tr['W_act'], F_nom=holding(beam, eps),
               W_wc=W_wc, F_wc=F_wc, strain_wc=strain_wc, t_wc=t_wc, width=width, W_wc_width=W_wc * max(1.0, width),
               runs=runs,
               feasible_R2_R4=bool(sw and strain_wc <= STRAIN_LIM and t_wc <= T_MAX),
               feasible=bool(sw and strain_wc <= STRAIN_LIM and t_wc <= T_MAX and F_wc >= F_REQ))
    return res


def run_search():
    t0 = time.time()
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    beam = Beam(N=40)
    nom = json.load(open('results/search_final.json'))
    eps_n, s_n, l_n = nom['x']
    pool = Pool(2)
    log(f'nominal final optimum: eps={eps_n:.5f} s_a={s_n:.4f} l_a={l_n:.4f}')
    log(f'uncertainty: e_eps {E_EPS}, e_s {E_S}, e_k {E_K}, e_E {E_E}; command (1+{DELTA}) kcrit(nominal)')

    # ---- 1. nominal optimum under uncertainty
    rn = robust_eval(beam, eps_n, s_n, l_n, pool=pool)
    log('\n1. NOMINAL OPTIMUM UNDER UNCERTAINTY (modulus nominal in the table)')
    log('    e_eps   e_s     e_k   | kcrit L  k_act/kcrit  switched  strain [%]  t_close [ms]  F_hold [N]')
    for r in rn['runs']:
        e = r['e']
        log(f'   {e[0]:+.2f}  {e[1]:+.3f}  {e[2]:+.2f}  |  {r["kcrit"]:.3f}    {r["k_act"]/r["kcrit"]:.3f}        '
            f'{r["switched"]:.0f}       {r["strain"]*100:.3f}       {r["t_close"]*1e3:.2f}         {r["F_hold"]:.4f}')
    log(f'   worst case (modulus at its worst): F_hold {rn["F_wc"]:.4f} N, strain {rn["strain_wc"]*100:.3f}%, '
        f't_close {rn["t_wc"]*1e3:.2f} ms, W {rn["W_wc"]*1e3:.4f} mJ; switches in all corners: {rn["ok"]}')
    log(f'   quasi-static margin would need delta = {rn["delta_static"]:.3f} (corner triggers '
        + ', '.join(f'{k:.3f}' for k in rn['corner_kcrit']) + f'; nominal {rn["kcrit"]:.3f})')

    # ---- 2. (A) R1 by a larger end shortening
    eps_F = eps_for_holding(beam, F_REQ / (1 - E_E))
    eps_R = eps_F / (1 - E_EPS)
    log(f'\n2. (A) R1 BY END SHORTENING: F_hold(eps_F) = {F_REQ}/(1-{E_E}) -> eps_F = {eps_F:.5f}; '
        f'eps_R = eps_F/(1-{E_EPS}) = {eps_R:.5f} (nominal F_hold {holding(beam, eps_R):.4f} N)')
    sa_R = np.round(np.arange(0.22, 0.4001, 0.02), 3)
    la_R = np.round(np.arange(0.10, 0.3001, 0.04), 3)
    from design import _job_final
    mR = pool.map(_job_final, [(eps_R, s, l) for l in la_R for s in sa_R], chunksize=2)
    np.savetxt('results/robust_map_R1.csv', np.array([[r[c] for c in COLS_FINAL] for r in mR]), delimiter=',',
               header=','.join(COLS_FINAL), comments='')
    okR = [r for r in mR if r['switched'] > 0]
    iR = int(np.argmin([r['strain'] for r in okR]))
    log(f'   nominal map at eps_R ({len(mR)} designs, s_a {sa_R[0]}-{sa_R[-1]}, l_a {la_R[0]}-{la_R[-1]}): '
        f'least strain {okR[iR]["strain"]*100:.3f}% at s_a={okR[iR]["s_a"]:.2f}, l_a={okR[iR]["l_a"]:.2f}; '
        f'{sum(r["strain"] <= STRAIN_LIM for r in okR)} designs meet the strain limit even without errors')

    # ---- 3. (B) R1 by a wider strip; screen the nominal map for a strain margin
    mp = np.genfromtxt('results/map_final.csv', delimiter=',', names=True)
    F_wc_n = rn['F_wc']
    log(f'\n3. (B) R1 BY WIDTH: at eps = {eps_n:.5f} the worst-case holding force is {F_wc_n:.4f} N per b0 = 10 mm, '
        f'so b/b0 = {F_REQ/F_wc_n:.4f} (b = {10*F_REQ/F_wc_n:.2f} mm)')
    tested, rob = [], []
    for frac in SCREEN_STRAIN:
        m = mp[(mp['switched'] > 0) & (mp['strain'] <= frac * STRAIN_LIM) & (mp['t_close'] <= T_MAX)]
        m = m[np.argsort(m['W_act'])]
        cand = [(float(r['s_a']), float(r['l_a'])) for r in m if (float(r['s_a']), float(r['l_a'])) not in tested][:N_SCREEN]
        log(f'   candidates with nominal strain <= {frac*100:.0f}% of the limit: {len(cand)}')
        for s_a, l_a in cand:
            tested.append((s_a, l_a))
            r = robust_eval(beam, eps_n, s_a, l_a, pool=pool)
            rob.append(r)
            log(f'   s_a={s_a:.3f} l_a={l_a:.3f}: W_nom {r["W_nom"]*1e3:.4f} mJ, worst case strain '
                f'{r["strain_wc"]*100:.3f}%, t_close {r["t_wc"]*1e3:.2f} ms, W {r["W_wc"]*1e3:.4f} mJ, '
                f'switches {r["ok"]}, R2-R4 {r["feasible_R2_R4"]}  [{time.time()-t0:.0f} s]')
        if any(r['feasible_R2_R4'] for r in rob):
            break
    good = [r for r in rob if r['feasible_R2_R4']]
    rr = min(good, key=lambda r: r['W_wc_width']) if good else None
    if rr is not None:
        log(f'   robust design (B): eps={eps_n:.5f} s_a={rr["s_a"]:.3f} l_a={rr["l_a"]:.3f}, b/b0 = {rr["width"]:.4f}; '
            f'worst case W {rr["W_wc_width"]*1e3:.4f} mJ (nominal optimum {rn["W_wc"]*1e3:.4f} mJ at b0), '
            f'strain {rr["strain_wc"]*100:.3f}%, t_close {rr["t_wc"]*1e3:.2f} ms, F_hold {rr["F_wc"]*rr["width"]:.4f} N')
    else:
        log('   no screened design meets R2-R4')
    pool.close()
    log(f'\n{len(rob) + 1} robust evaluations, {time.time() - t0:.0f} s')
    json.dump(dict(uncertainty=dict(e_eps=E_EPS, e_s=E_S, e_k=E_K, e_E=E_E, switch_margin=SWITCH_MARGIN, delta=DELTA),
                   nominal=dict(x=[eps_n, s_n, l_n], robust_eval=rn),
                   option_A=dict(eps_F=eps_F, eps_R=eps_R, map_s_a=sa_R.tolist(), map_l_a=la_R.tolist(),
                                 least_strain=okR[iR]),
                   option_B=dict(screened=rob, robust=rr, x=None if rr is None else [eps_n, rr['s_a'], rr['l_a']],
                                 width=None if rr is None else rr['width'])),
              open('results/robust.json', 'w'), indent=1, default=float)
    with open('results/robust.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def _mc_job(args):
    eps, s_a, l_a, sign, k_cmd, e = args
    return scenario(Beam(N=40), eps, s_a, l_a, sign, k_cmd, e[0], e[1], e[2])


def run_montecarlo(n=60, seed=1):
    """Random realizations (uniform in the box) of the nominal optimum and the robust design (B)."""
    t0 = time.time()
    rob = json.load(open('results/robust.json'))
    rng = np.random.default_rng(seed)
    E = np.column_stack([rng.uniform(-E_EPS, E_EPS, n), rng.uniform(-E_S, E_S, n),
                         rng.uniform(-E_K, E_K, n), rng.uniform(-E_E, E_E, n)])
    rn, rr = rob['nominal']['robust_eval'], rob['option_B']['robust']
    designs = dict(nominal=(rob['nominal']['x'], rn, 1.0))
    if rr is not None:
        designs['robust'] = (rob['option_B']['x'], rr, rob['option_B']['width'])
    out, lines = {}, []
    for name, (x, re_, width) in designs.items():
        eps, s_a, l_a = x
        jobs = [(eps, s_a, l_a, re_['sign'], re_['k_cmd'], e[:3]) for e in E]
        with Pool(2) as pool:
            res = pool.map(_mc_job, jobs)
        for r, e in zip(res, E):                       # modulus error and width: scaling only
            r['F_hold'] *= width * (1 + e[3]); r['W_act'] *= width * (1 + e[3]); r['t_close'] /= np.sqrt(1 + e[3])
            r['e'] = list(e)
        ok = np.array([r['switched'] > 0 and r['F_hold'] >= F_REQ and r['strain'] <= STRAIN_LIM
                       and r['t_close'] <= T_MAX for r in res])
        out[name] = dict(x=x, width=width, k_cmd=re_['k_cmd'], success=float(ok.mean()), results=res)
        s = (f'{name} (b/b0 = {width:.3f}): {ok.sum()}/{n} realizations meet all requirements; switched '
             f'{sum(r["switched"] > 0 for r in res)}/{n}, F_hold>=F_req {sum(r["F_hold"] >= F_REQ for r in res)}/{n}, '
             f'strain<=lim {sum(r["strain"] <= STRAIN_LIM for r in res)}/{n}, t_close<=T_max '
             f'{sum(r["t_close"] <= T_MAX for r in res)}/{n}; largest strain {max(r["strain"] for r in res)*100:.3f}%')
        print(s, flush=True)
        lines.append(s)
    json.dump(dict(n=n, seed=seed, samples=E.tolist(), designs=out), open('results/montecarlo.json', 'w'),
              indent=1, default=float)
    with open('results/robust.txt', 'a') as fh:
        fh.write('\nMONTE CARLO (uniform samples in the uncertainty box)\n' + '\n'.join(lines)
                 + f'\n({time.time()-t0:.0f} s)\n')
    plot_montecarlo(out)


def plot_montecarlo(out):
    """Figure robust_montecarlo from the Monte Carlo results (dict as stored in results/montecarlo.json)."""
    from plotstyle import plt, save, BLUE, ORANGE, INK
    # one point per sample; dashed lines are the requirements
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.45))
    SHOW = {'nominal': 'final, 10 mm', 'robust': 'wide, 11.41 mm'}
    for name, c, mk in (('nominal', ORANGE, 'x'), ('robust', BLUE, 'o')):
        if name not in out:
            continue
        R = out[name]['results']
        F = np.array([r['F_hold'] for r in R]); S = np.array([r['strain'] for r in R]) * 100
        ax.plot(S, F, mk, color=c, ms=3.5, mew=1.0, mfc='none' if mk == 'o' else c,
                label=f'{SHOW[name]}: {out[name]["success"]*100:.0f}% pass')
    ax.axhline(F_REQ, color=INK, lw=0.7, ls='--')
    ax.axvline(STRAIN_LIM * 100, color=INK, lw=0.7, ls='--')
    ax.set_xlabel(r'Largest bending strain, $\epsilon_{\max}$ [%]'); ax.set_ylabel(r'Holding force, $F_{\rm hold}$ [N]')
    ax.legend(loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=2, fontsize=7, borderaxespad=0.2,
              columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout()
    save(fig, 'robust_montecarlo')


def check_N80(n_corners=2):
    """
    The corners with the largest strain for the robust design (results/robust.json, N = 40)
    simulated again with N = 80 and dt = t*/8000, as the final design was checked.
    """
    t0 = time.time()
    rob = json.load(open('results/robust.json'))
    B = rob['option_B']
    rr, x = B['robust'], B['x']
    runs = sorted(rr['runs'], key=lambda r: -r['strain'])[:n_corners]
    lines = [f'robust design eps={x[0]:.5f} s_a={x[1]:.3f} l_a={x[2]:.3f}, b/b0={B["width"]:.4f}; '
             f'command {rr["k_cmd"]:.4f}/L for every corner (set for the nominal design)',
             ' e_eps   e_s     e_k   | strain N=40   strain N=80   t_close N=80   switched N=80']
    out = []
    for r in runs:
        e = r['e']
        r80 = scenario(Beam(N=80), x[0], x[1], x[2], rr['sign'], rr['k_cmd'], e[0], e[1], e[2], dt_frac=1 / 8000)
        out.append(dict(e=e, strain_N40=r['strain'], strain_N80=r80['strain'], t_close_N80=r80['t_close'],
                        switched_N80=r80['switched']))
        lines.append(f'{e[0]:+.2f}  {e[1]:+.3f}  {e[2]:+.2f}  | {r["strain"]*100:.3f}%       '
                     f'{r80["strain"]*100:.3f}%        {r80["t_close"]*1e3:.2f} ms        {r80["switched"]:.0f}')
    lines.append(f'total time {time.time() - t0:.0f} s')
    print('\n'.join(lines))
    with open('results/robust_N80.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(dict(x=x, width=B['width'], corners=out), open('results/robust_N80.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'search':
        run_search()
    elif len(sys.argv) > 1 and sys.argv[1] == 'montecarlo':
        run_montecarlo()
    elif len(sys.argv) > 1 and sys.argv[1] == 'check80':
        check_N80()
    elif len(sys.argv) > 1 and sys.argv[1] == 'figure':          # redraw from results/montecarlo.json
        plot_montecarlo(json.load(open('results/montecarlo.json'))['designs'])
    else:
        print(__doc__)
