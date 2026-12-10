"""
actuator.py -- what the curvature command asks of a real actuator (final report, Section IV-G).

    python actuator.py           (about 2 minutes; run after `python design.py search_final`)
    python actuator.py figure    (redraw the figure from results/actuator.json)
    -> results/actuator.json, results/actuator.txt, figures/final_actuator.pdf/png

In the model the actuator is a natural curvature kbar over the patch (beam.kappa0).  A
real actuator could be a layer of active material bonded to one face of the strip, of
thickness t_a and modulus E_a, which tries to strain by eps_a (its free actuation strain,
for example the contraction of a heated shape-memory alloy).  For the two-layer strip in
plane bending, classical lamination theory (per unit width, z measured from the bottom
face of the strip, strip 0 < z < h, layer h < z < h + t_a) gives

    [A B; B D] [e0; kappa] = [N*; M*],
    A = sum E_i t_i,   B = sum E_i (z_top^2 - z_bot^2) / 2,   D = sum E_i (z_top^3 - z_bot^3) / 3,
    N* = E_a t_a eps_a,   M* = E_a eps_a ((h + t_a)^2 - h^2) / 2,

so the free curvature (no load) is kappa_f = (A M* - B N*) / (A D - B^2), and the bending
stiffness of the pair about its own neutral axis is D - B^2 / A.  In the beam model the pair
is a natural curvature kappa_f and a stiffness factor 1 + alpha under the patch, with
alpha = (D - B^2/A) / (E h^3 / 12) - 1 (Beam.add_patch_stiffness).  The layer also
stretches the strip under it while it acts; the model leaves that out.  The free curvature
is checked against Timoshenko's bimetal formula (S. Timoshenko, J. Opt. Soc. Am. 11, 1925).

Steps
1. the command of the final design, kbar = (1 + delta) kcrit / L, and what it means:
   radius, the moment that would hold the strip straight, the mean power of the ramp;
2. the patch stiffness alpha* at which the closing strain reaches the 1 % limit (both
   patches stiffen the strip, as in cycle.py), and the trigger at each alpha;
3. for each modulus ratio n = E_a / E, the least free strain that gives the command with
   alpha <= alpha*, over all layer thicknesses (also with alpha <= 1 for comparison);
4. the families of active materials in Madden et al., IEEE J. Oceanic Eng. 29 (2004)
   706-728 (moduli, strains and strain rates from their tables), placed against that curve.
thickness.py repeats steps 2 and 3 for the best patch of each strip thickness.
MAE 263F (Fall 2026), Yuyang Liu.
"""
import json
import sys
import numpy as np
from beam import Beam
from design import evaluate_final, open_state, DELTA, STRAIN_LIM, T_MAX, ZETA_CLOSE
from closing import close, T_RISE, T_RING

# modulus ratio and layer-thickness grids
N_GRID = np.logspace(-5, 2, 141)          # E_a / E
M_GRID = np.logspace(-5, 2, 2801)         # t_a / h
ALPHAS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
RISE = [0.02, 0.05, 0.08, 0.11, 0.14]      # rise times of the command [t*]

# Active materials, from the tables of Madden et al. 2004 (read as the authors' manuscript):
# modulus range [Pa], free-strain range [-], strain rate [%/s] as listed there.
# The material tables give only a maximum strain for dielectric elastomers; their lower bound (20 %)
# and the NiTi range (1-8 %) are from the summary table (Table XIII) of the same paper.
FAMILIES = [
    dict(name='Dielectric elastomer (silicone)', E=(0.1e6, 1.0e6), strain=(0.20, 1.20), rate=34000,
         note='strain 20-120 %, modulus 0.1-1 MPa, 34 000 %/s at 12 % strain'),
    dict(name='Dielectric elastomer (acrylic)', E=(1.0e6, 3.0e6), strain=(0.20, 3.80), rate=450,
         note='strain 20-380 %, modulus 1-3 MPa, 450 %/s (4500 %/s modified)'),
    dict(name='Ionic polymer-metal composite', E=(0.05e9, 0.1e9), strain=(0.005, 0.033), rate=3.3,
         note='strain 0.5-3.3 %, modulus 0.05-0.1 GPa, 3.3 %/s'),
    dict(name='Conducting polymer', E=(0.2e9, 3.0e9), strain=(0.02, 0.20), rate=12,
         note='strain 2-20 % (text: about 2 %), modulus 0.2-3 GPa, 12 %/s typical'),
    dict(name='Ferroelectric polymer', E=(0.4e9, 1.2e9), strain=(0.035, 0.07), rate=2000,
         note='strain 3.5-7 %, modulus 0.4-1.2 GPa, 2000 %/s at 0.1 % strain'),
    dict(name='Shape-memory alloy (NiTi)', E=(20e9, 83e9), strain=(0.01, 0.08), rate=300,
         note='strain 1-8 %, modulus 20-83 GPa, 300 %/s'),
]


def laminate(m, n):
    """Strip of unit thickness and modulus with a layer of thickness m and modulus n on top.
    Returns (kappa_f * h per unit eps_a, alpha, mid-plane strain of the strip per unit eps_a)."""
    m = np.asarray(m, float)
    z1, z2 = 1.0, 1.0 + m
    A = 1.0 + n * m
    B = 0.5 * z1 ** 2 + 0.5 * n * (z2 ** 2 - z1 ** 2)
    D = z1 ** 3 / 3 + n * (z2 ** 3 - z1 ** 3) / 3
    Ns, Ms = n * m, 0.5 * n * (z2 ** 2 - z1 ** 2)
    det = A * D - B ** 2
    kh = (A * Ms - B * Ns) / det
    e0 = (D * Ns - B * Ms) / det                 # strain at z = 0 (bottom face of the strip)
    alpha = (D - B ** 2 / A) * 12.0 - 1.0
    return kh, alpha, e0 + 0.5 * kh              # strain at z = h/2


def timoshenko(m, n):
    """kappa * h per unit mismatch strain from Timoshenko (1925), layers (1, 1) and (m, n)."""
    mm, nn = 1.0 / m, 1.0 / n                    # thickness and modulus ratio of layer 1 to layer 2
    H = 1.0 + m
    return 6 * (1 + mm) ** 2 / (H * (3 * (1 + mm) ** 2 + (1 + mm * nn) * (mm ** 2 + 1 / (mm * nn))))


def least_strain(n, alpha_max, kbar_of_alpha, h):
    """Least eps_a giving the command with alpha <= alpha_max, and the layer thickness used."""
    kh, alpha, emid = laminate(M_GRID, n)
    ok = alpha <= alpha_max
    if not ok.any():
        return np.nan, np.nan, np.nan, np.nan
    need = kbar_of_alpha(alpha[ok]) * h / kh[ok]
    i = np.argmin(need)
    return need[i], M_GRID[ok][i], alpha[ok][i], emid[ok][i] * need[i]


def run():
    sr = json.load(open('results/search_final.json'))
    eps, s_a, l_a = sr['x']
    b0 = Beam(N=40)
    L, h, E = b0.L, b0.h, b0.E
    out = dict(eps=eps, s_a=s_a, l_a=l_a, h=h, E=E, L=L, b=b0.b, delta=DELTA, strain_lim=STRAIN_LIM)
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    # 0. check of the laminate solution against Timoshenko's closed form
    rng = np.random.default_rng(0)
    mm, nn = 10 ** rng.uniform(-2, 1, 200), 10 ** rng.uniform(-4, 2, 200)
    err = max(abs(laminate(m, n)[0] / timoshenko(m, n) - 1) for m, n in zip(mm, nn))
    out['timoshenko_max_rel_error'] = err
    log(f'laminate free curvature vs Timoshenko (1925), 200 random (t_a/h, E_a/E): max relative difference {err:.1e}')
    log(f'equal layers (t_a = h, E_a = E): kappa_f = {laminate(1.0, 1.0)[0] * 2:.4f} eps_a / (h + t_a)  (Timoshenko: 1.5)')

    # 1. the command
    r0 = evaluate_final(b0, eps, s_a, l_a)
    kbar = (1 + DELTA) * r0['kcrit'] / L
    t_r = T_RISE * b0.tstar
    out.update(kcrit=r0['kcrit'], kbar=kbar, W_act=r0['W_act'], t_ramp=t_r,
               moment=b0.EI * kbar, power=r0['W_act'] / t_r)
    log(f'\nfinal design: s_a = {s_a:.4f}, l_a = {l_a:.4f} (patch {l_a*L*1e3:.1f} mm long), b = {b0.b*1e3:.0f} mm, h = {h*1e3:.2f} mm')
    log(f'command kbar = (1 + {DELTA}) x {r0["kcrit"]:.4f}/L = {kbar:.2f} 1/m  (radius {1e3/kbar:.1f} mm, '
        f'kbar h/2 = {kbar*h/2*100:.3f} %)')
    log(f'moment that holds the patch straight E I kbar = {b0.EI*kbar*1e3:.2f} N mm; work {r0["W_act"]*1e3:.3f} mJ '
        f'over the {t_r*1e3:.2f} ms ramp -> mean power {r0["W_act"]/t_r:.3f} W')

    # 1b. how slow may the actuator be: closing with slower ramps of the same command
    qo = open_state(b0, eps)
    k0 = b0.kappa0(s_a, l_a, r0['sign'] * kbar)
    log('\nrise time of the command: closing time, largest strain, switched (closing time limit '
        f'{T_MAX*1e3:.0f} ms)')
    rise = []
    for trf in RISE:
        rr = close(b0, qo, k0, mode='pulse', zeta=ZETA_CLOSE, t_r=trf, t_max=1.5 + T_RING, stop_when_safe=True)
        tc = rr['t_end_stroke'] * b0.tstar if rr['t_end_stroke'] is not None else np.nan
        sw = rr['t_safe'] is not None and rr['t_safe'] <= 1.5
        stv = max(r0['strain_ramp'], rr['peak_strain'])
        rise.append(dict(t_r=trf * b0.tstar, t_close=tc, strain=stv, switched=float(sw)))
        log(f'  {trf*b0.tstar*1e3:5.2f} ms: closing time {tc*1e3:6.2f} ms, strain {stv*100:.3f} %, switched {int(sw)}')
    out['rise_scan'] = rise
    trs = np.array([x['t_r'] for x in rise])
    tcs = np.array([x['t_close'] for x in rise])
    good = np.array([x['switched'] > 0 and x['strain'] <= STRAIN_LIM for x in rise])
    k = int(np.argmax(tcs > T_MAX))
    t_r_max = trs[k - 1] + (T_MAX - tcs[k - 1]) * (trs[k] - trs[k - 1]) / (tcs[k] - tcs[k - 1])
    out['t_r_max'] = t_r_max
    log(f'slowest ramp that still closes in {T_MAX*1e3:.0f} ms: {t_r_max*1e3:.2f} ms '
        f'(linear between {trs[k-1]*1e3:.2f} and {trs[k]*1e3:.2f} ms; switched and within the strain limit '
        f'up to there: {bool(good[:k].all())})')

    # 2. patch stiffness budget
    log('\npatch stiffness (both patches): alpha, trigger kcrit L, holding force, strain, closing time')
    rows = []
    for a in ALPHAS:
        b = Beam(N=40)
        b.add_patch_stiffness([(s_a, l_a), (1 - s_a, l_a)], a)
        r = r0 if a == 0 else evaluate_final(b, eps, s_a, l_a)
        rows.append(dict(alpha=a, kcrit=r['kcrit'], F_hold=r['F_hold'], strain=r['strain'], t_close=r['t_close'],
                         switched=r['switched']))
        log(f'  {a:5.3f}   {r["kcrit"]:.4f}   {r["F_hold"]:.4f} N   {r["strain"]*100:.3f} %   {r["t_close"]*1e3:.2f} ms'
            f'   switched {int(r["switched"])}')
    out['alpha_scan'] = rows
    al = np.array([r['alpha'] for r in rows])
    st = np.array([r['strain'] for r in rows])
    kc = np.array([r['kcrit'] for r in rows])
    i = int(np.argmax(st > STRAIN_LIM))
    a_star = al[i - 1] + (STRAIN_LIM - st[i - 1]) * (al[i] - al[i - 1]) / (st[i] - st[i - 1])
    out['alpha_star'] = a_star
    log(f'strain limit reached at alpha* = {a_star:.3f} (linear between the two neighbouring runs)')
    # trigger at larger alpha from cycle.py (results/cycle.json) for the alpha <= 1 comparison
    cyc = json.load(open('results/cycle.json'))
    ext = sorted({(float(r[0]), float(r[2])) for r in cyc['stiffness'] if r[0] > al[-1]})   # (alpha, kcrit L)
    al_all = np.r_[al, [e[0] for e in ext]]
    kc_all = np.r_[kc, [e[1] for e in ext]]

    def kbar_of_alpha(a):
        return (1 + DELTA) * np.interp(a, al_all, kc_all) / L

    # 3. least free strain against modulus ratio
    curve = {}
    for tag, amax in (('budget', a_star), ('alpha1', 1.0)):
        res = np.array([least_strain(n, amax, kbar_of_alpha, h) for n in N_GRID])
        curve[tag] = dict(alpha_max=amax, eps_a=res[:, 0].tolist(), t_over_h=res[:, 1].tolist(),
                          alpha=res[:, 2].tolist(), e_mid=res[:, 3].tolist())
    out['n_grid'] = N_GRID.tolist()
    out['curve'] = curve
    eb = np.array(curve['budget']['eps_a'])
    j = int(np.nanargmin(eb))
    log(f'\nleast free strain with alpha <= alpha*: {eb[j]*100:.2f} % at E_a/E = {N_GRID[j]:.3g} '
        f'(t_a/h = {curve["budget"]["t_over_h"][j]:.4f}); at E_a/E = 1e-3: '
        f'{np.interp(-3, np.log10(N_GRID), eb)*100:.1f} %; at E_a/E = 10: {np.interp(1, np.log10(N_GRID), eb)*100:.2f} %')
    # thin stiff layer: alpha = 3p/(1+p) and kappa h = 6 p eps_a/(1+4p), p = (E_a t_a)/(E h)
    p = a_star / (3 - a_star)
    e_thin = kbar_of_alpha(a_star) * h * (1 + 4 * p) / (6 * p)
    out['eps_thin_limit'] = e_thin
    log(f'thin-layer limit: p = alpha*/(3 - alpha*) = {p:.4f}, eps_a = kbar h (1 + 4p)/(6p) = {e_thin*100:.2f} %')

    # 4. families of active materials
    log(f'\nactive materials (Madden et al. 2004) against the least free strain with alpha <= alpha*; strain rate '
        f'needed for the {t_r*1e3:.2f} ms ramp and for the slowest ramp ({t_r_max*1e3:.2f} ms):')
    log('  family                            E_a/E            free strain   needed   t_a       strip mid-plane   needed rate [%/s]   listed')
    log('                                                     [%]           [%]      [mm]      strain [%]        0.94 ms  slowest     [%/s]')
    fam_out = []
    for f in FAMILIES:
        n_lo, n_hi = f['E'][0] / E, f['E'][1] / E
        ns = np.logspace(np.log10(n_lo), np.log10(n_hi), 41)
        best = min((least_strain(n, a_star, kbar_of_alpha, h) + (n,) for n in ns), key=lambda x: x[0])
        need, m_opt, a_opt, e_mid, n_best = best
        r_fast, r_slow = need / t_r * 100, need / t_r_max * 100
        fam_out.append(dict(f, n=(n_lo, n_hi), need=need, n_best=n_best, t_a=m_opt * h, alpha=a_opt,
                            strip_strain=e_mid, end_shortening_change=abs(e_mid) * l_a / eps,
                            rate_needed=r_fast, rate_needed_slowest=r_slow,
                            enough_strain=bool(f['strain'][1] >= need), fast_enough=bool(f['rate'] >= r_slow)))
        log(f'  {f["name"]:32s}  {n_lo:.1e}-{n_hi:.1e}  {f["strain"][0]*100:5.1f}-{f["strain"][1]*100:4.0f}   '
            f'{need*100:7.2f}   {m_opt*h*1e3:7.4f}   {e_mid*100:+7.3f}           {r_fast:7.0f}  {r_slow:7.0f}   {f["rate"]:7.0f}'
            f'   strain {"yes" if f["strain"][1] >= need else "no "}, rate {"yes" if f["rate"] >= r_slow else "no"}')
    out['families'] = fam_out
    log('  (strip mid-plane strain x l_a / eps: ' + ', '.join(f'{f["name"].split(" (")[0]} {f["end_shortening_change"]*100:.1f} %'
                                                           for f in fam_out) + ' of the end shortening)')
    with open('results/actuator.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(out, open('results/actuator.json', 'w'), indent=1, default=float)


def plot():
    from plotstyle import plt, save, BLUE, ORANGE, INK, MUTED
    from matplotlib.patches import Rectangle
    d = json.load(open('results/actuator.json'))
    n = np.array(d['n_grid'])
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for f in d['families']:
        (n0, n1), (e0, e1) = f['n'], f['strain']
        ferro = f['name'].startswith('Ferroelectric')
        ax.add_patch(Rectangle((n0, e0 * 100), n1 - n0, (e1 - e0) * 100, facecolor='#bdbdbd' if ferro else '#dedede',
                               edgecolor=MUTED, lw=0.5, zorder=1 + ferro))
        if f['name'].startswith('Ionic'):
            ax.text(n0 / 1.2, e0 * 100, 'IPMC', fontsize=6.5, color=INK, ha='right', va='bottom', zorder=3)
        elif f['name'].startswith('Conducting'):
            ax.text(n1 * 1.2, e1 * 100, 'conducting\npolymer', fontsize=6.5, color=INK, ha='left', va='top',
                    linespacing=0.95, zorder=3)
        elif f['name'].startswith('Shape'):
            ax.text(np.sqrt(n0 * n1), e0 * 100 / 1.12, 'NiTi SMA', fontsize=6.5, color=INK, ha='center', va='top', zorder=3)
        elif ferro:
            cp = [g for g in d['families'] if g['name'].startswith('Conducting')][0]
            ax.annotate('ferroelectric\npolymer', xy=(np.sqrt(n0 * n1), e0 * 100),
                        xytext=(np.sqrt(n0 * n1), cp['strain'][0] * 100 / 1.15), textcoords='data', fontsize=6.5,
                        color=INK, ha='center', va='top', linespacing=0.95,
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.5, shrinkA=0, shrinkB=0), zorder=3)
    de = [f for f in d['families'] if f['name'].startswith('Dielectric')]
    x_de = np.sqrt(min(f['n'][0] for f in de) * max(f['n'][1] for f in de))
    ax.text(x_de, min(f['strain'][0] for f in de) * 100 / 1.12, 'dielectric\nelastomers', fontsize=6.5, color=INK,
            ha='center', va='top', linespacing=0.95, zorder=3)
    ax.plot(n, np.array(d['curve']['budget']['eps_a']) * 100, color=BLUE, zorder=4,
            label=rf'$\alpha\leq\alpha^*={d["alpha_star"]:.2f}$')
    ax.plot(n, np.array(d['curve']['alpha1']['eps_a']) * 100, '--', color=ORANGE, lw=1.1, zorder=4,
            label=r'$\alpha\leq 1$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1e-5, 1e2)
    ax.set_ylim(0.3, 1000)
    ax.set_xlabel(r'Modulus ratio of the active layer, $E_a/E$ [–]')
    ax.set_ylabel(r'Free actuation strain, $\epsilon_a$ [%]')
    sec = ax.secondary_xaxis('top', functions=(lambda x: x * d['E'] / 1e9, lambda x: x * 1e9 / d['E']))
    sec.set_xlabel(r'Modulus of the active layer, $E_a$ [GPa]', fontsize=7)
    sec.tick_params(labelsize=7)
    ax.legend(loc='lower left', handlelength=1.8, borderaxespad=0.3, title='patch stiffness', title_fontsize=7)
    fig.tight_layout(pad=0.3)
    save(fig, 'final_actuator')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'figure':
        plot()
    else:
        run()
        plot()
