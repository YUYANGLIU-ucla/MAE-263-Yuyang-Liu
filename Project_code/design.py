"""
design.py -- design evaluation, grid maps and constrained search (Algorithm 2 of the
proposal).  MAE 263F (Fall 2026), Yuyang Liu.

Midterm evaluation (quasi-static strain, command held, implicit Euler):
    python design.py grid            -> results/grid.csv          (~12 min)
    python design.py search          -> results/search.json       (~6 min)
Final evaluation (pulse closing, strain over the whole closing action, trapezoidal rule):
    python design.py grid_final      -> results/grid_final.csv    (~20 min)
    python design.py search_final    -> results/map_final.csv, results/search_final.json (~30 min)
    python design.py verify_final    -> repeats the N = 80 verification and the references only

Design variables d = (eps, s_a, l_a):
    eps  end shortening / L,  s_a  patch centre / L,  l_a  patch length / L.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
from beam import Beam
from snap import buckle, critical_point_force, indentation_curve, trigger, snap_dynamics, settle_and_release
from closing import close, ZETA as ZETA_CLOSE, T_RING

# ---- requirements of the gripper element (design choices) ---------------------------
F_REQ = 0.5          # required holding force [N]
T_MAX = 0.010        # required closing time [s]
STRAIN_LIM = 0.01    # allowed bending strain
DELTA = 0.10         # the command is (1 + DELTA) times the trigger curvature
BOUNDS = dict(eps=(0.005, 0.05), l_a=(0.10, 0.30))     # s_a between l_a/2 and 0.5

_open = {}


_hold = {}


def open_state(beam, eps):
    """Buckled open state for this end shortening (cached)."""
    key = (beam.N, beam.L, beam.h, beam.E, round(eps, 10), beam.stiff.tobytes())
    if key not in _open:
        _open[key] = buckle(beam, eps)[0]
    return _open[key]


def holding(beam, eps, barrier=False):
    """Holding force [N] of the closed state = snap-through force of the midpoint (cached)."""
    qo = open_state(beam, eps)
    key = (beam.N, beam.L, beam.h, beam.E, round(eps, 10), beam.stiff.tobytes())
    if key not in _hold:
        _hold[key] = critical_point_force(beam, qo, 0.5)[0]
    F = _hold[key]
    if not barrier:
        return F
    w, Fw, E, asym, lam = indentation_curve(beam, qo)
    return F, E.max() - E[0]


def eps_for_holding(beam, F_target, rtol=5e-6):
    """
    End shortening at which the simulated holding force equals F_target.  The force grows
    with eps; the root is bracketed by 5% steps from the Pandey et al. estimate
    F = 129.53 (EI/L^2) sqrt(eps - 80.76 h^2/(12 L^2)) and refined by regula falsi
    (Illinois variant) until |F - F_target| < rtol F_target.
    """
    S = beam.h**2 / (12 * beam.L**2)
    FS = beam.EI / beam.L**2
    f = lambda e: holding(beam, e) - F_target
    a = (F_target / FS / 129.53) ** 2 + 80.76 * S
    fa = f(a)
    b = a * (1.05 if fa < 0 else 0.95)
    fb = f(b)
    while fa * fb > 0:
        a, fa = b, fb
        b = a * (1.05 if fa < 0 else 0.95)
        fb = f(b)
    c, fc = (a, fa) if abs(fa) < abs(fb) else (b, fb)
    for _ in range(60):
        if abs(fc) < rtol * F_target:
            break
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if fc * fb < 0:
            a, fa = b, fb
        else:
            fa *= 0.5
        b, fb = c, fc
    return c


def evaluate(beam, eps, s_a, l_a, delta=DELTA, dt_frac=1 / 4000):
    """All performance measures of one design (function EVALUATE of Algorithm 2)."""
    qo = open_state(beam, eps)
    res = dict(eps=eps, s_a=s_a, l_a=l_a, F_hold=holding(beam, eps), w0=beam.ymid(qo),
               kcrit=np.nan, sign=0.0, W_act=np.nan, W_net=np.nan, strain=np.nan, w_on=np.nan, t_snap=np.nan, switched=0.0)
    # try both directions of the command and keep the one that needs less work
    best = None
    for sgn in (+1.0, -1.0):
        t_ = trigger(beam, qo, s_a, l_a, sign=sgn)
        if t_['kcrit'] is not None and (best is None or t_['W_act'] < best['W_act']):
            best = t_
    tr = best
    if tr is None:
        return res                                    # neither direction switches the arch
    res.update(kcrit=tr['kcrit'], sign=tr['sign'], W_act=tr['W_act'], W_net=tr['W_net'], strain=tr['strain'])
    k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + delta) * tr['kcrit'] / beam.L)
    # hold the command until the strip settles, then switch the actuator off
    q_on, q_off = settle_and_release(beam, tr['q'], k0)
    res['w_on'] = beam.ymid(q_on)
    res['switched'] = float(beam.ymid(q_off) < -0.5 * res['w0'])
    if res['switched'] and res['w_on'] < 0:
        dyn = snap_dynamics(beam, qo, k0, w_target=res['w_on'], dt_frac=dt_frac)
        if dyn['t_snap'] is not None:
            res['t_snap'] = dyn['t_snap'] * beam.tstar    # seconds
    return res


def _job(args):
    return evaluate(Beam(N=40), *args)


COLS = ['eps', 's_a', 'l_a', 'F_hold', 'w0', 'kcrit', 'sign', 'W_act', 'W_net', 'strain', 'w_on', 't_snap', 'switched']


def run_grid():
    eps_list = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
    sa_list = np.round(np.arange(0.05, 0.5001, 0.025), 3)
    la_list = [0.1, 0.2, 0.3]
    jobs = [(e, s, l) for l in la_list for e in eps_list for s in sa_list if s >= l / 2 - 1e-9]
    t0 = time.time()
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap(_job, jobs, chunksize=2)):
            rows.append([r[c] for c in COLS])
            if (i + 1) % 20 == 0:
                print(f'{i + 1}/{len(jobs)} designs, {time.time() - t0:.0f} s', flush=True)
                np.savetxt('results/grid.csv', np.array(rows), delimiter=',', header=','.join(COLS), comments='')
    np.savetxt('results/grid.csv', np.array(rows), delimiter=',', header=','.join(COLS), comments='')
    print(f'grid done: {len(rows)} designs, {time.time() - t0:.0f} s')


# ---- constrained search ----------------------------------------------------------------
def objective(beam, d, W_ref, log=None):
    """Penalized objective of eq. (5): W_act/W_ref + 100 * (sum of constraint violations)."""
    eps, s_a, l_a = d
    lo, hi = BOUNDS['eps']
    if not (lo <= eps <= hi and BOUNDS['l_a'][0] <= l_a <= BOUNDS['l_a'][1] and l_a / 2 <= s_a <= 0.5):
        return 1e6                                    # outside the design space
    r = evaluate(beam, eps, s_a, l_a)
    if not np.isfinite(r['kcrit']) or not r['switched'] or not np.isfinite(r['t_snap']):
        J = 1e3
    else:
        viol = (max(0.0, (F_REQ - r['F_hold']) / F_REQ) + max(0.0, (r['t_snap'] - T_MAX) / T_MAX)
                + max(0.0, (r['strain'] - STRAIN_LIM) / STRAIN_LIM))
        J = r['W_act'] / W_ref + 100.0 * viol
    if log is not None:
        log.append(dict(r, J=J))
    return J


def nelder_mead(f, x0, step, xtol=2e-3, ftol=1e-2, maxit=80):
    """Minimal Nelder-Mead simplex search (reflection, expansion, contraction, shrink)."""
    n = len(x0)
    simplex = [np.array(x0, float)] + [np.array(x0, float) + step[i] * np.eye(n)[i] for i in range(n)]
    fval = [f(x) for x in simplex]
    for it in range(maxit):
        order = np.argsort(fval)
        simplex = [simplex[i] for i in order]
        fval = [fval[i] for i in order]
        size = max(np.max(np.abs(x - simplex[0]) / np.abs(step)) for x in simplex[1:])
        if size < xtol / np.max(np.abs(step)) or (fval[-1] - fval[0]) < ftol * abs(fval[0]) and size < 0.2:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if fr < fval[0]:
            xe = centroid + 2 * (centroid - simplex[-1])
            fe = f(xe)
            simplex[-1], fval[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fval[-2]:
            simplex[-1], fval[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < fval[-1]:
                simplex[-1], fval[-1] = xc, fc
            else:                                      # shrink towards the best point
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
                fval = [fval[0]] + [f(x) for x in simplex[1:]]
    i = int(np.argmin(fval))
    return simplex[i], fval[i], it + 1


def run_search():
    grid = np.genfromtxt('results/grid.csv', delimiter=',', names=True)
    ok = (grid['switched'] > 0) & np.isfinite(grid['t_snap']) & (grid['F_hold'] >= F_REQ) \
        & (grid['t_snap'] <= T_MAX) & (grid['strain'] <= STRAIN_LIM)
    best = grid[ok][np.argmin(grid[ok]['W_act'])]
    print('best feasible grid point:', {c: float(best[c]) for c in COLS})
    beam = Beam(N=40)
    W_ref = float(best['W_act'])
    log = []
    t0 = time.time()
    x, J, nit = nelder_mead(lambda d: objective(beam, d, W_ref, log),
                            [best['eps'], best['s_a'], best['l_a']], step=[-0.003, 0.02, 0.03])
    print(f'Nelder-Mead pass 1: {nit} iterations, x = {x}, J = {J:.4f}')
    # restart from the result with a smaller simplex to confirm the optimum
    x, J, nit2 = nelder_mead(lambda d: objective(beam, d, W_ref, log), x, step=[0.001, -0.007, 0.01])
    print(f'Nelder-Mead pass 2: {nit2} iterations, x = {x}, J = {J:.4f}')
    print(f'{len(log)} evaluations, {time.time() - t0:.0f} s')
    final40 = evaluate(beam, *x)
    final80 = evaluate(Beam(N=80), *x, dt_frac=1 / 8000)
    print('optimum (N=40):', final40)
    print('re-check (N=80, half time step):', final80)
    # reference designs at the same end shortening and patch length
    ref_center = evaluate(beam, x[0], 0.5, x[2])
    ref_035 = evaluate(beam, x[0], 0.35, x[2])
    # sensitivity: patch position errors and different overdrive
    sens = [evaluate(beam, x[0], x[1] + ds, x[2]) for ds in (-0.02, -0.01, 0.01, 0.02)]
    over = [evaluate(beam, *x, delta=dlt) for dlt in (0.02, 0.05, 0.2, 0.4)]
    for ds, r in zip((-0.02, -0.01, 0.01, 0.02), sens):
        print(f'  s_a {ds:+.2f}: kcrit {r["kcrit"]:.3f}, W_act {r["W_act"]*1e3:.4f} mJ, strain {r["strain"]*100:.2f}%, '
              f't_snap {r["t_snap"]*1e3:.2f} ms, switched {r["switched"]}')
    for dlt, r in zip((0.02, 0.05, 0.2, 0.4), over):
        print(f'  delta {dlt}: t_snap {r["t_snap"]*1e3:.2f} ms, switched {r["switched"]}')
    with open('results/search.json', 'w') as fh:
        json.dump(dict(requirements=dict(F_req=F_REQ, t_max=T_MAX, strain_lim=STRAIN_LIM, delta=DELTA),
                       grid_best={c: float(best[c]) for c in COLS}, x=list(map(float, x)), J=float(J),
                       iterations=[nit, nit2], final_N40=final40, final_N80=final80,
                       ref_center=ref_center, ref_035=ref_035,
                       sensitivity_s_a={str(ds): r for ds, r in zip((-0.02, -0.01, 0.01, 0.02), sens)},
                       overdrive={str(dlt): r for dlt, r in zip((0.02, 0.05, 0.2, 0.4), over)},
                       history=log),
                  fh, indent=1, default=float)


# ======================================================================================
# Final evaluation: pulse closing and strain over the whole closing action
# ======================================================================================
def evaluate_final(beam, eps, s_a, l_a, delta=DELTA, zeta=ZETA_CLOSE, dt_frac=1 / 4000):
    """
    Performance of one design for the final report.  Quasi-static part as in evaluate();
    the closing action is then simulated (closing.close, pulse mode: command rises to
    (1+delta) kcrit in 1 ms and is switched off at the end of the stroke; the run goes on
    for closing.T_RING = 0.5 t* after the closed state is guaranteed).
      strain_ramp : largest bending strain during the quasi-static ramp (midterm measure)
      strain_dyn  : largest bending strain during the closing action, ringing included
      strain      : the larger of the two (the constrained quantity)
      strain_stroke : largest bending strain up to the guarantee (stroke only)
      t_peak      : time of the largest dynamic strain [s]
      t_close     : time from the command to the end of the stroke [s]
      E_res_off   : energy above the closed state when the command is switched off / barrier
      t_safe      : time after which the energy criterion guarantees the closed state [s]
      switched    : 1 if that guarantee is reached within 1.5 t*
    """
    qo = open_state(beam, eps)
    res = dict(eps=eps, s_a=s_a, l_a=l_a, F_hold=holding(beam, eps), w0=beam.ymid(qo),
               kcrit=np.nan, sign=0.0, W_act=np.nan, W_net=np.nan, strain_ramp=np.nan, strain_dyn=np.nan,
               strain=np.nan, t_close=np.nan, E_res_off=np.nan, t_safe=np.nan, switched=0.0,
               strain_stroke=np.nan, t_peak=np.nan)
    best = None
    for sgn in (+1.0, -1.0):
        t_ = trigger(beam, qo, s_a, l_a, sign=sgn)
        if t_['kcrit'] is not None and (best is None or t_['W_act'] < best['W_act']):
            best = t_
    if best is None:
        return res
    tr = best
    res.update(kcrit=tr['kcrit'], sign=tr['sign'], W_act=tr['W_act'], W_net=tr['W_net'], strain_ramp=tr['strain'])
    k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + delta) * tr['kcrit'] / beam.L)
    r = close(beam, qo, k0, mode='pulse', zeta=zeta, dt_frac=dt_frac, t_max=1.5 + T_RING, stop_when_safe=True)
    res['strain_dyn'] = r['peak_strain']
    res['strain'] = max(tr['strain'], r['peak_strain'])
    res['t_peak'] = r['t_peak_strain'] * beam.tstar
    if r['t_end_stroke'] is not None:
        res['t_close'] = r['t_end_stroke'] * beam.tstar
    if r['E_res_off'] is not None:
        res['E_res_off'] = r['E_res_off']
    if r['t_safe'] is not None and r['t_safe'] <= 1.5:
        res['t_safe'] = r['t_safe'] * beam.tstar
        res['strain_stroke'] = r['peak_strain_safe']
        res['switched'] = 1.0
    return res


COLS_FINAL = ['eps', 's_a', 'l_a', 'F_hold', 'w0', 'kcrit', 'sign', 'W_act', 'W_net', 'strain_ramp', 'strain_dyn',
              'strain', 't_close', 'E_res_off', 't_safe', 'switched', 'strain_stroke', 't_peak']


def _job_final(args):
    return evaluate_final(Beam(N=40), *args)


def run_grid_final():
    eps_list = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
    sa_list = np.round(np.arange(0.05, 0.5001, 0.025), 3)
    la_list = [0.1, 0.2, 0.3]
    jobs = [(e, s, l) for e in eps_list for l in la_list for s in sa_list if s >= l / 2 - 1e-9]
    t0 = time.time()
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap(_job_final, jobs, chunksize=3)):
            rows.append([r[c] for c in COLS_FINAL])
            if (i + 1) % 21 == 0:
                print(f'{i + 1}/{len(jobs)} designs, {time.time() - t0:.0f} s', flush=True)
                np.savetxt('results/grid_final.csv', np.array(rows), delimiter=',', header=','.join(COLS_FINAL), comments='')
    np.savetxt('results/grid_final.csv', np.array(rows), delimiter=',', header=','.join(COLS_FINAL), comments='')
    print(f'grid done: {len(rows)} designs, {time.time() - t0:.0f} s')


def feasible_final(r):
    """True if a final-evaluation result meets all requirements."""
    return (r['switched'] > 0 and np.isfinite(r['t_close']) and r['F_hold'] >= F_REQ
            and r['t_close'] <= T_MAX and r['strain'] <= STRAIN_LIM)


def objective_final(beam, d, W_ref, log=None):
    """W_act/W_ref + 100 * (sum of relative constraint violations); 1e3 if the strip does not switch."""
    eps, s_a, l_a = d
    lo, hi = BOUNDS['eps']
    if not (lo <= eps <= hi and BOUNDS['l_a'][0] <= l_a <= BOUNDS['l_a'][1] and l_a / 2 <= s_a <= 0.5):
        return 1e6
    r = evaluate_final(beam, eps, s_a, l_a)
    if not np.isfinite(r['kcrit']) or not r['switched'] or not np.isfinite(r['t_close']):
        J = 1e3
    else:
        viol = (max(0.0, (F_REQ - r['F_hold']) / F_REQ) + max(0.0, (r['t_close'] - T_MAX) / T_MAX)
                + max(0.0, (r['strain'] - STRAIN_LIM) / STRAIN_LIM))
        J = r['W_act'] / W_ref + 100.0 * viol
    if log is not None:
        log.append(dict(r, J=J))
    return J


MAP_SA = np.round(np.arange(0.24, 0.3601, 0.01), 3)      # map of the final search: 13 patch positions
MAP_LA = np.round(np.arange(0.10, 0.3001, 0.02), 3)      # ... x 11 patch lengths


def _job_final_kw(kw):
    return evaluate_final(Beam(N=40), **kw)


def _job_N80(args):
    return evaluate_final(Beam(N=80), *args, dt_frac=1 / 8000)


def run_search_final(verify_only=False):
    """
    Final design (Algorithm 2 with the final evaluation).
    1. The holding force depends on eps only and grows with it, while the actuator work and
       the strain grow with eps as well (results/grid_final.csv), so the force constraint is
       active: eps = eps_min with F_hold(eps_min) = F_req (slightly above, by 1e-5).
    2. At eps_min the closing is mapped over (s_a, l_a)      -> results/map_final.csv.
    3. Nelder-Mead over (s_a, l_a) from the feasible map point with the least work.
    4. Verification with N = 80 and half the time step: feasible designs at N = 40 (map and
       Nelder-Mead) are checked in order of increasing work, with the N = 40 strain limit
       tightened by the largest strain ratio N = 80 / N = 40 seen so far; the final design is
       the least-work checked design that meets every requirement at both resolutions.
    5. Reference designs and sensitivities around the final design.
    verify_only=True repeats steps 4-5 with the map and the Nelder-Mead history on file.
    """
    t0 = time.time()
    beam = Beam(N=40)
    if verify_only:
        old = json.load(open('results/search_final.json'))
        eps_min, log, nit, nit2, J = old['eps_min'], old['history'], *old['iterations'], old['J']
        mp = np.genfromtxt('results/map_final.csv', delimiter=',', names=True)
        maps = [{c: float(row[c]) for c in COLS_FINAL} for row in mp]
        feas = [r for r in maps if feasible_final(r)]
        best = old['map']['best']
        x40 = old.get('x_N40', old['x'])
    else:
        eps_min = eps_for_holding(beam, F_REQ * (1 + 1e-5))
        print(f'eps_min = {eps_min:.6f}: F_hold = {holding(beam, eps_min):.6f} N  [{time.time() - t0:.0f} s]', flush=True)
        # ---- 1. map at eps_min
        jobs = [(eps_min, s, l) for l in MAP_LA for s in MAP_SA]
        with Pool(2) as pool:
            maps = pool.map(_job_final, jobs, chunksize=2)
        np.savetxt('results/map_final.csv', np.array([[r[c] for c in COLS_FINAL] for r in maps]), delimiter=',',
                   header=','.join(COLS_FINAL), comments='')
        feas = [r for r in maps if feasible_final(r)]
        print(f'map: {len(maps)} designs, {len(feas)} feasible  [{time.time() - t0:.0f} s]', flush=True)
        best = min(feas, key=lambda r: r['W_act'])
        W_ref = best['W_act']
        print(f'  least work on the map: s_a={best["s_a"]:.3f} l_a={best["l_a"]:.3f} W={W_ref*1e3:.4f} mJ, '
              f'strain {best["strain"]*100:.3f}%', flush=True)
        # ---- 2. Nelder-Mead over (s_a, l_a)
        log = []
        J2 = lambda y: objective_final(beam, (eps_min, y[0], y[1]), W_ref, log)
        y, J, nit = nelder_mead(J2, [best['s_a'], best['l_a']], step=[-0.01, -0.02], xtol=1e-3, maxit=60)
        print(f'Nelder-Mead pass 1: {nit} iterations, (s_a, l_a) = {y}, J = {J:.4f}  [{time.time() - t0:.0f} s]', flush=True)
        y, J, nit2 = nelder_mead(J2, y, step=[0.004, 0.008], xtol=5e-4, maxit=40)
        print(f'Nelder-Mead pass 2: {nit2} iterations, (s_a, l_a) = {y}, J = {J:.4f}  [{time.time() - t0:.0f} s]', flush=True)
        x40 = None
    # ---- 3. verification at N = 80, half time step
    cand, seen = [], set()
    for r in sorted([r for r in maps + log if feasible_final(r)], key=lambda r: r['W_act']):
        key = (round(r['s_a'], 6), round(r['l_a'], 6))
        if key not in seen:
            seen.add(key)
            cand.append(r)
    if x40 is None:
        x40 = [float(eps_min), float(cand[0]['s_a']), float(cand[0]['l_a'])]
    print(f'{len(log)} Nelder-Mead evaluations, {len(cand)} feasible designs at N = 40; least work: {x40}', flush=True)
    # The strain at N = 80 is a few per cent higher than at N = 40 near the optimum (the peak
    # often comes from the ringing, which the finer mesh resolves better).  The candidates are
    # therefore taken from those whose N = 40 strain is below limit / rho, where rho is the
    # largest ratio strain(N=80)/strain(N=40) seen so far, two at a time in order of work.
    checked, ok, rho, done = [], [], 1.0, set()
    with Pool(2) as pool:
        while not ok:
            batch = [r for r in cand if r['strain'] <= STRAIN_LIM / rho
                     and (round(r['s_a'], 6), round(r['l_a'], 6)) not in done][:2]
            if not batch or len(checked) >= 30:
                raise RuntimeError('no design passed the N = 80 verification')
            res = pool.map(_job_N80, [(r['eps'], r['s_a'], r['l_a']) for r in batch])
            for r40, r80 in zip(batch, res):
                done.add((round(r40['s_a'], 6), round(r40['l_a'], 6)))
                checked.append(dict(N40=r40, N80=r80, rho=rho))
                print(f'  N=80 check (strain at N=40 <= {STRAIN_LIM/rho*100:.3f}%) s_a={r40["s_a"]:.4f} l_a={r40["l_a"]:.4f}: '
                      f'W {r40["W_act"]*1e3:.4f} -> {r80["W_act"]*1e3:.4f} mJ, strain {r40["strain"]*100:.3f} -> '
                      f'{r80["strain"]*100:.3f}%, F_hold {r80["F_hold"]:.4f} N, t_close {r80["t_close"]*1e3:.2f} ms, '
                      f'feasible {feasible_final(r80)}  [{time.time() - t0:.0f} s]', flush=True)
                if feasible_final(r80):
                    ok.append((r40, r80))
            rho = max([rho] + [c['N80']['strain'] / c['N40']['strain'] for c in checked])
    ok.sort(key=lambda p: p[0]['W_act'])
    r40, final80 = ok[0]
    x = [float(r40['eps']), float(r40['s_a']), float(r40['l_a'])]
    final40 = evaluate_final(beam, *x)
    print('final design (N=40):', final40)
    print('final design (N=80, half time step):', final80, flush=True)
    # ---- 4. references and sensitivities
    kws = dict(midterm_optimum=dict(zip(('eps', 's_a', 'l_a'), json.load(open('results/search.json'))['x'])),
               center=dict(eps=x[0], s_a=0.5, l_a=x[2]), s_a_035=dict(eps=x[0], s_a=0.35, l_a=x[2]),
               least_work_N40=dict(eps=x40[0], s_a=x40[1], l_a=x40[2]),
               previous_search=dict(eps=0.0153386, s_a=0.27029, l_a=0.16512))   # first final search (stroke-only strain)
    for ds in (-0.02, -0.01, 0.01, 0.02):
        kws[f's_a{ds:+.2f}'] = dict(eps=x[0], s_a=x[1] + ds, l_a=x[2])
    for dl in (-0.02, 0.02):
        kws[f'l_a{dl:+.2f}'] = dict(eps=x[0], s_a=x[1], l_a=x[2] + dl)
    for fe in (1.02, 1.05):
        kws[f'eps_x{fe:.2f}'] = dict(eps=x[0] * fe, s_a=x[1], l_a=x[2])
    for dlt in (0.05, 0.2):
        kws[f'delta_{dlt}'] = dict(eps=x[0], s_a=x[1], l_a=x[2], delta=dlt)
    with Pool(2) as pool:
        others = dict(zip(kws, pool.map(_job_final_kw, list(kws.values()))))
    for k, r in others.items():
        print(f'  {k:16s}: W_act {r["W_act"]*1e3:.4f} mJ, strain ramp {r["strain_ramp"]*100:.3f}% / closing '
              f'{r["strain_dyn"]*100:.3f}% (stroke {r["strain_stroke"]*100:.3f}%), t_close {r["t_close"]*1e3:.2f} ms, '
              f'F_hold {r["F_hold"]:.3f} N, switched {r["switched"]:.0f}, feasible {feasible_final(r)}')
    print(f'total {time.time() - t0:.0f} s')
    refs = ('midterm_optimum', 'center', 's_a_035', 'least_work_N40', 'previous_search')
    with open('results/search_final.json', 'w') as fh:
        json.dump(dict(requirements=dict(F_req=F_REQ, t_max=T_MAX, strain_lim=STRAIN_LIM, delta=DELTA, zeta=ZETA_CLOSE,
                                         t_ring=T_RING),
                       eps_min=float(eps_min), map=dict(s_a=MAP_SA.tolist(), l_a=MAP_LA.tolist(), n=len(maps),
                                                         n_feasible=len(feas), best=best),
                       x=x, x_N40=x40, J=float(J), iterations=[nit, nit2], n_evaluations=len(log),
                       final_N40=final40, final_N80=final80, verification=checked,
                       references={k: others[k] for k in refs},
                       sensitivity={k: v for k, v in others.items() if k not in refs},
                       history=log),
                  fh, indent=1, default=float)


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'grid':
        run_grid()
    elif len(sys.argv) > 1 and sys.argv[1] == 'search':
        run_search()
    elif len(sys.argv) > 1 and sys.argv[1] == 'grid_final':
        run_grid_final()
    elif len(sys.argv) > 1 and sys.argv[1] == 'search_final':
        run_search_final()
    elif len(sys.argv) > 1 and sys.argv[1] == 'verify_final':
        run_search_final(verify_only=True)
    else:
        print(__doc__)
