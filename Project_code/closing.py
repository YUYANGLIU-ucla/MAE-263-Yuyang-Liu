"""
closing.py -- dynamics of closing: actuator pulse with finite rise and fall times,
peak strain over the whole closing action, residual energy versus the energy barrier,
and settling time versus damping.   MAE 263F (Fall 2026), Yuyang Liu.

    python closing.py        (about 8 minutes; run after `python design.py search_final`)
    -> results/closing.json, results/closing.txt, figures/closing_*.pdf/png
    python closing.py ringing   (about 5 minutes): check of T_RING, see ringing_check()
    -> results/ringing_check.json, results/ringing_check.txt

Two ways of closing are compared:
  'hold'  : the command rises to its level in t_r and stays on (midterm report).
  'pulse' : the command rises in t_r and is switched off (falls in t_f) as soon as the
            midpoint stops moving towards the closed side for the first time, i.e. at
            the end of the stroke.  A limit switch at the jaw could detect this.
Time stepping uses the trapezoidal rule (no numerical damping), see the README.

Energy criterion (actuator off, damping >= 0): if the midpoint is below the clamp line
and the total energy above the closed state, E_res = kinetic + E(q) - E(closed), is
smaller than the energy barrier between the two states, the strip can never return
to the open state.  Every configuration with midpoint height 0 has at least the energy
of the asymmetric saddle (the constrained minimum at w = 0), and the total energy
cannot grow.  The criterion is sufficient, not necessary.

The largest bending strain is not always reached during the stroke: in some designs it
comes in the first oscillation after the switch-off.  Design evaluations therefore keep
simulating T_RING = 0.5 t* after the guarantee and take the largest strain of the whole run.
"""
import json
import time
import numpy as np
from beam import Beam, curvature, energy, advance_trapezoid
from snap import buckle, trigger, natural_frequencies, mirror, indentation_curve

T_RISE = 0.02          # rise time of the actuator command [t*]   (about 1 ms)
T_FALL = 0.02          # fall time of the actuator command [t*]
ZETA = 0.02            # damping ratio of the lowest mode (design evaluation)
SETTLE_TOL = 0.05      # settled: every node within 5% of w0 of the final shape
T_RING = 0.5           # simulated time after the guarantee [t*].  The largest strain can occur in
                       # the first oscillation after the switch-off; in 4 t* runs of 21 designs
                       # around the final optimum it came at most 0.086 t* after t_safe
                       # (python closing.py ringing -> results/ringing_check.txt).

_barrier = {}


def barrier_energy(beam, q_open):
    """
    Energy barrier between the open and the closed state with the actuator off:
    energy of the asymmetric saddle (midpoint at the clamp line) minus the energy of
    the open state.  Found from the displacement-controlled indentation path, whose
    energy maximum is the saddle (the reaction force vanishes there).  Cached.
    """
    key = (beam.N, beam.L, beam.h, beam.E, round(beam.L - q_open[beam.ndof - 4], 12), beam.stiff.tobytes())
    if key not in _barrier:
        w, F, E, asym, lam = indentation_curve(beam, q_open)
        i = int(np.argmax(E))
        if not (lam[i] > 0 and asym[i] > 0):          # must be the stable (asymmetric) saddle
            raise RuntimeError('energy barrier: the indentation path did not reach the asymmetric branch')
        _barrier[key] = E[i] - E[0]
    return _barrier[key]


def max_strain(beam, q):
    """Largest bending strain h |kappa_k| / (2 l_k) of a configuration."""
    return np.max(np.abs(curvature(beam, q)) / beam.lk) * beam.h / 2


def close(beam, q_start, k0_cmd, mode='pulse', zeta=ZETA, dt_frac=1 / 4000, t_r=T_RISE,
          t_f=T_FALL, t_release=None, t_max=1.5, stop_when_safe=True, t_after_safe=T_RING,
          record=False, store_every=0, q_final=None):
    """
    Simulate one switching action from rest at q_start (open or closed state).
    k0_cmd   : natural curvature at full command (array from beam.kappa0).
    mode     : 'pulse' (switch off at the end of the stroke), 'hold', or 'timed'
               (switch off at t_release, in units of t*).
    t_max    : simulated time [t*];  with stop_when_safe the run stops t_after_safe
               after the energy criterion guarantees the new state (pulse/timed modes),
               so that the largest strain of the ringing after the switch-off is counted.
    q_final  : shape used for the settling measure (default: mirror of q_start for a
               pulse, i.e. the other stable state).
    Returns dict (times in units of t*):
      t_end_stroke : time of the first stop of the midpoint on the far side (= release
                     time in pulse mode),
      t_off        : time the command starts to fall (None for 'hold'),
      E_res_off    : residual energy at t_off, in units of the barrier,
      t_safe       : first time the energy criterion guarantees the new state,
      peak_strain  : largest bending strain during the run, t_peak_strain its time,
      peak_strain_safe : largest bending strain up to t_safe,
      w_end        : midpoint height at the end of the run / |w0|,
      t_settle     : last time any node is more than SETTLE_TOL*|w0| from q_final,
      hist         : rows t, ymid/|w0|, kinetic/barrier, E_res/barrier, strain, deviation/|w0|.
    """
    dt = dt_frac * beam.tstar
    w0 = abs(beam.ymid(q_start))
    side = -np.sign(beam.ymid(q_start))              # sign of the target side
    q_other = mirror(beam, q_start)                  # other stable state (actuator off)
    E_other = energy(beam, q_other)
    dEb = barrier_energy(beam, q_start if side < 0 else q_other)
    if q_final is None:
        q_final = q_other
    gamma = 2 * zeta * natural_frequencies(beam, q_start, nmodes=1)[0]
    t_off = t_release if mode == 'timed' else None

    def level(t):
        up = min(1.0, t / t_r) if t_r > 0 else 1.0
        if t_off is not None and t > t_off:
            return up * (max(0.0, 1.0 - (t - t_off) / t_f) if t_f > 0 else 0.0)
        return up

    q, u = q_start.copy(), np.zeros(beam.ndof)
    out = dict(t_end_stroke=None, t_off=t_off, E_res_off=None, t_safe=None, peak_strain=max_strain(beam, q),
               t_peak_strain=0.0, peak_strain_safe=None)
    hist, shapes = [], []
    v_prev = 0.0
    n_max = int(round(t_max / dt_frac))
    for n in range(n_max):
        ta, tb = n * dt_frac, (n + 1) * dt_frac
        q, u, g = advance_trapezoid(beam, q, u, dt, k0=lambda f: level(ta + f * (tb - ta)) * k0_cmd, gamma=gamma)
        y = side * beam.ymid(q)                      # > 0 on the target side
        v = side * u[2 * beam.mid + 1]
        lev = level(tb)
        KE = 0.5 * np.sum(beam.m * u**2)
        E_res = KE + energy(beam, q) - E_other       # energy above the target state, actuator off
        st = max_strain(beam, q)
        if st > out['peak_strain']:
            out['peak_strain'], out['t_peak_strain'] = st, tb
        if out['t_end_stroke'] is None and y > 0 and v_prev > 0 and v <= 0:
            out['t_end_stroke'] = tb
            if mode == 'pulse':
                t_off = tb
                out['t_off'] = tb
        if t_off is not None and out['E_res_off'] is None and tb >= t_off:
            out['E_res_off'] = E_res / dEb
        if out['t_safe'] is None and lev == 0.0 and y > 0 and E_res < dEb:
            out['t_safe'] = tb
            out['peak_strain_safe'] = out['peak_strain']
        dev = np.max(np.abs(q[1::2] - q_final[1::2])) / w0
        if record:
            hist.append((tb, beam.ymid(q) / w0, KE / dEb, E_res / dEb, st, dev))
        if store_every and (n + 1) % store_every == 0:
            shapes.append((tb, q.copy()))
        v_prev = v
        if stop_when_safe and out['t_safe'] is not None and tb >= out['t_safe'] + t_after_safe - 1e-12:
            break
    out['w_end'] = beam.ymid(q) / w0
    out['q'] = q
    out['barrier'] = dEb
    if record:
        H = np.array(hist)
        out['hist'] = H
        bad = np.where(H[:, 5] > SETTLE_TOL)[0]
        out['t_settle'] = H[bad[-1], 0] if len(bad) else 0.0
        # settled only if the last 0.1 t* of the run stay within the tolerance
        out['settled'] = bool(len(bad) == 0 or H[bad[-1], 0] < H[-1, 0] - 0.1)
    out['shapes'] = shapes
    return out


# ----------------------------------------------------------------------------------
# Study for the report
# ----------------------------------------------------------------------------------
def plot_release(sweep, runs, t_stop, ms):
    """Figure closing_release: residual energy vs release time, settling time vs damping."""
    from plotstyle import plt, save, BLUE, ORANGE, INK, MUTED
    sweep = np.asarray(sweep)
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.05))
    ok = sweep[:, 2] > 0
    ax[0].plot(sweep[:, 0] * ms, sweep[:, 1], '-', color=BLUE, lw=1.0)
    ax[0].plot(sweep[ok, 0] * ms, sweep[ok, 1], 'o', color=BLUE, ms=3.5, label='stays closed')
    ax[0].plot(sweep[~ok, 0] * ms, sweep[~ok, 1], 'x', color=ORANGE, ms=5, mew=1.5, label='reopens')
    ax[0].axhline(1.0, color=INK, lw=0.8, ls='--', label='barrier')
    ax[0].axvline(t_stop * ms, color=MUTED, lw=0.7, ls=':')
    ax[0].set_ylim(0.6, 3.6)
    ax[0].set_xlabel(r'Switch-off time, $t_{\rm off}$ [ms]'); ax[0].set_ylabel(r'Residual energy, $E_{\rm res}/\Delta E_b$ [–]')
    ax[0].legend(loc='upper right', ncol=1, fontsize=7, handlelength=1.2, handletextpad=0.3, labelspacing=0.2,
                 borderaxespad=0.1)
    ax[0].set_title('(a)', loc='left', fontsize=8)
    zs = np.array([0.01, 0.02, 0.05, 0.1])
    for mode, c, mk, ls in (('hold', ORANGE, 's', '--'), ('pulse', BLUE, 'o', '-')):
        t = np.array([runs[f'{mode}_{z}']['t_settle'] for z in zs]) * ms
        st = np.array([bool(runs[f'{mode}_{z}']['settled']) and runs[f'{mode}_{z}']['t_settle'] < 2.9 for z in zs])
        ax[1].loglog(zs[st], t[st], mk + ls, color=c, ms=3.5, label=mode)
        if (~st).any():
            ax[1].loglog(zs[~st], t[~st], mk, color=c, ms=4.5, mfc='none')
    ax[1].annotate('open symbol:\nnot settled\nwithin 141 ms', (0.0185, 170), fontsize=7, color=INK, va='bottom')
    ax[1].set_ylim(9, 600)
    ax[1].set_xlabel(r'Damping ratio, $\zeta$ [%]'); ax[1].set_ylabel('Settling time, $t_s$ [ms]')
    ax[1].set_xticks(zs); ax[1].set_xticklabels(['1', '2', '5', '10'])
    ax[1].set_yticks([10, 20, 50, 100, 200]); ax[1].set_yticklabels(['10', '20', '50', '100', '200']); ax[1].minorticks_off()
    ax[1].legend(loc='lower left', fontsize=7, borderaxespad=0.1)
    ax[1].set_title('(b)', loc='left', fontsize=8)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'closing_release')


def main():
    from plotstyle import plt, save, BLUE, ORANGE, AQUA, INK, MUTED, BLUES
    from design import DELTA
    t0 = time.time()
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    sr = json.load(open('results/search_final.json'))      # final design
    eps, s_a, l_a = sr['x']
    beam = Beam(N=40)
    ms = beam.tstar * 1e3
    qo, _ = buckle(beam, eps)
    w0 = beam.ymid(qo)
    tr = trigger(beam, qo, s_a, l_a, sign=1.0)
    k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + DELTA) * tr['kcrit'] / beam.L)
    dEb = barrier_energy(beam, qo)
    log(f'final design eps={eps:.5f} s_a={s_a:.4f} l_a={l_a:.4f}; barrier {dEb*1e3:.4f} mJ, '
        f'W_act {tr["W_act"]*1e3:.4f} mJ ({tr["W_act"]/dEb*100:.1f}% of the barrier)')
    log(f'command: (1+{DELTA}) kcrit, rise and fall time {T_RISE} t* = {T_RISE*ms:.2f} ms; trapezoidal rule, dt = t*/4000')

    # --- 1. peak strain: step command vs finite rise time, mesh convergence
    log('\n1. PEAK STRAIN DURING CLOSING (hold mode, zeta = 0.02, 0.6 t*)')
    conv = {}
    for t_r, Ns in ((0.0, (40, 80)), (T_RISE, (40, 80, 160))):     # a step does not converge with N anyway
        for N in Ns:
            b = Beam(N=N)
            qo_N, _ = buckle(b, eps)
            tr_N = trigger(b, qo_N, s_a, l_a, sign=1.0)
            k0_N = b.kappa0(s_a, l_a, (1 + DELTA) * tr_N['kcrit'] / b.L)
            r = close(b, qo_N, k0_N, mode='hold', t_r=t_r, t_max=0.6, stop_when_safe=False,
                      dt_frac=1 / 4000 if N == 40 else 1 / 8000)
            conv[f'{t_r}_{N}'] = r['peak_strain']
            log(f'   rise time {t_r:.2f} t*, N={N:3d}: peak strain {r["peak_strain"]*100:.3f}%   (ramp to trigger: {tr_N["strain"]*100:.3f}%)')

    # --- 2. hold vs pulse for several damping ratios (long runs)
    log('\n2. HOLD VERSUS PULSE (3 t* runs)')
    from snap import settle_and_release
    q_on = settle_and_release(beam, tr['q'], k0)[0]          # held shape (settling reference for 'hold')
    runs = {}
    for zeta in (0.01, 0.02, 0.05, 0.1):
        for mode in ('hold', 'pulse'):
            r = close(beam, qo, k0, mode=mode, zeta=zeta, t_max=3.0, stop_when_safe=False, record=True,
                      q_final=q_on if mode == 'hold' else None)
            H = r['hist']
            i_arr = int(np.argmax(H[:, 1] < -0.5))           # first time past -0.5 w0
            runs[f'{mode}_{zeta}'] = dict(t_end_stroke=r['t_end_stroke'], t_off=r['t_off'], E_res_off=r['E_res_off'],
                                          t_safe=r['t_safe'], peak_strain=r['peak_strain'], w_end=r['w_end'],
                                          max_back=H[i_arr:, 1].max(), t_settle=r['t_settle'],
                                          settled=r['settled'], hist=H)
            st = f'{r["t_settle"]*ms:.1f} ms' + ('' if r['settled'] else ' (not settled within 141 ms)')
            extra = (f', off at {r["t_off"]*ms:.1f} ms with E_res = {r["E_res_off"]:.2f} barrier, '
                     f'safe after {r["t_safe"]*ms:.1f} ms' if mode == 'pulse' else '')
            log(f'   zeta={zeta:<4}  {mode:5s}: end of stroke {r["t_end_stroke"]*ms:.1f} ms, highest midpoint after '
                f'passing -0.5 w0: {H[i_arr:, 1].max():+.2f} w0, final {r["w_end"]:+.3f} w0, settled {st}, '
                f'peak strain {r["peak_strain"]*100:.3f}%{extra}')

    # --- 3. release time sweep (zeta = 0.02)
    log('\n3. RELEASE TIME SWEEP (zeta = 0.02, timed release)')
    t_stop = runs['pulse_0.02']['t_off']
    sweep = []
    for tp in sorted(set(np.round(np.r_[np.linspace(0.06, 0.40, 18), t_stop], 4))):
        r = close(beam, qo, k0, mode='timed', t_release=tp, zeta=0.02, t_max=3.0, stop_when_safe=False, record=True)
        H = r['hist']
        closed = r['w_end'] < 0 and H[-1, 3] < 1.0
        bad = np.where(H[:, 5] > SETTLE_TOL)[0]
        ts = H[bad[-1], 0] if len(bad) else 0.0
        sweep.append((tp, r['E_res_off'], float(closed), ts if closed else np.nan, r['peak_strain']))
        log(f'   release at {tp*ms:5.1f} ms: E_res {r["E_res_off"]:.2f} barrier, '
            f'{"stays closed" if closed else "REOPENS"}, settled after {ts*ms:.1f} ms, peak strain {r["peak_strain"]*100:.3f}%')
    sweep = np.array(sweep)

    with open('results/closing.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(dict(design=dict(eps=eps, s_a=s_a, l_a=l_a), barrier_J=dEb, W_act_J=tr['W_act'],
                   strain_convergence=conv,
                   runs={k: {kk: vv for kk, vv in v.items() if kk != 'hist'} for k, v in runs.items()},
                   release_sweep=sweep.tolist()),
              open('results/closing.json', 'w'), indent=1, default=float)

    # --- figures
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    for zeta, c, ls in ((0.02, BLUE, '-'), (0.1, ORANGE, '--')):
        H = runs[f'hold_{zeta}']['hist']
        ax[0].plot(H[:, 0] * ms, H[:, 1], color=c, ls=ls, lw=1.0, label=rf'hold, $\zeta={zeta:g}$')
        H = runs[f'pulse_{zeta}']['hist']
        ax[1].plot(H[:, 0] * ms, H[:, 1], color=c, ls=ls, lw=1.0, label=rf'pulse, $\zeta={zeta:g}$')
    for a in ax:
        a.axhline(0, color=MUTED, lw=0.5)
        a.set_ylabel('Midpoint, $w/w_0$ [–]')
        a.set_ylim(-1.6, 1.3)
        a.legend(loc='upper right', ncol=2, fontsize=7, columnspacing=0.8, handlelength=1.8)
    ax[0].set_title('(a) command held', loc='left', fontsize=8)
    ax[1].set_title('(b) command switched off at the end of the stroke', loc='left', fontsize=8)
    ax[1].set_xlabel('Time, $t$ [ms]')
    ax[1].set_xlim(0, 141)
    fig.tight_layout(h_pad=0.6)
    save(fig, 'closing_hold_vs_pulse')

    plot_release(sweep, runs, t_stop, ms)
    log(f'\ntotal time {time.time() - t0:.0f} s')
    with open('results/closing.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


# ----------------------------------------------------------------------------------
# Check of T_RING: how long after the guarantee can the largest strain still come?
# ----------------------------------------------------------------------------------
def _ringing_job(d):
    """Pulse closing of design d = (eps, s_a, l_a), N = 40, simulated for 4 t*."""
    from design import DELTA
    eps, s_a, l_a = d
    b = Beam(N=40)
    qo, _ = buckle(b, eps)
    trs = [t for t in (trigger(b, qo, s_a, l_a, sign=s) for s in (1.0, -1.0)) if t['kcrit'] is not None]
    tr = min(trs, key=lambda t: t['W_act'])                  # same choice of sign as the design study
    k0 = b.kappa0(s_a, l_a, tr['sign'] * (1 + DELTA) * tr['kcrit'] / b.L)
    r = close(b, qo, k0, mode='pulse', t_max=4.0, stop_when_safe=False, record=True)
    H = r['hist']
    i = int(np.argmax(H[:, 4]))
    out = dict(eps=eps, s_a=s_a, l_a=l_a, t_off=r['t_off'], t_safe=r['t_safe'], peak=H[i, 4], t_peak=H[i, 0],
               strain_to_safe=None, strain_to_ring=None)
    if r['t_safe'] is not None:
        out['strain_to_safe'] = H[H[:, 0] <= r['t_safe'] + 1e-12, 4].max()
        out['strain_to_ring'] = H[H[:, 0] <= r['t_safe'] + T_RING + 1e-12, 4].max()
    return out


def ringing_check():
    """
    The final optimum and 20 designs around it (s_a = 0.26-0.33, l_a = 0.15-0.25, at
    eps_min), each closed with the pulse and simulated for 4 t* instead of stopping
    T_RING after t_safe.  Reports when the largest strain of the whole run occurs
    relative to t_safe, and whether stopping at t_safe + T_RING would have missed it.
    """
    from multiprocessing import Pool
    t0 = time.time()
    eps, s_a, l_a = json.load(open('results/search_final.json'))['x']
    designs = [(eps, s_a, l_a)] + [(eps, s, l) for l in (0.15, 0.165, 0.20, 0.25)
                                   for s in (0.26, 0.27, 0.28, 0.30, 0.33)]
    with Pool(2) as pool:
        res = pool.map(_ringing_job, designs)
    ts = Beam(N=40).tstar
    lines = [f'pulse closing, N = 40, zeta = {ZETA}, eps = {eps:.5f}, runs of 4 t* (t* = {ts*1e3:.1f} ms); '
             f'strains in %, times in ms',
             ' s_a     l_a   | up to t_safe  up to t_safe+T_RING  whole run | t_peak  t_safe  t_peak-t_safe']
    for o in res:
        if o['t_safe'] is None:
            lines.append(f'{o["s_a"]:.4f}  {o["l_a"]:.4f} | closed state not guaranteed within 4 t*')
            continue
        lines.append(f'{o["s_a"]:.4f}  {o["l_a"]:.4f} | {o["strain_to_safe"]*100:.3f}         '
                     f'{o["strain_to_ring"]*100:.3f}               {o["peak"]*100:.3f}   | '
                     f'{o["t_peak"]*ts*1e3:5.1f}   {o["t_safe"]*ts*1e3:5.1f}   {(o["t_peak"]-o["t_safe"])*ts*1e3:+5.1f}')
    ok = [o for o in res if o['t_safe'] is not None]
    delay = max(o['t_peak'] - o['t_safe'] for o in ok)
    after = sum(o['peak'] > o['strain_to_safe'] for o in ok)
    missed = sum(o['peak'] > o['strain_to_ring'] for o in ok)
    lines += [f'designs: {len(res)}, closed state guaranteed: {len(ok)}',
              f'largest strain after t_safe (in the ringing): {after} of {len(ok)}',
              f'latest strain peak after t_safe: {delay:.3f} t* = {delay*ts*1e3:.1f} ms (T_RING = {T_RING} t*)',
              f'designs whose peak would be missed by stopping at t_safe + T_RING: {missed}',
              f'total time {time.time() - t0:.0f} s']
    print('\n'.join(lines))
    with open('results/ringing_check.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    json.dump(dict(T_RING=T_RING, t_star=ts, designs=res), open('results/ringing_check.json', 'w'),
              indent=1, default=float)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'figures':       # redraw closing_release from the saved data
        d = json.load(open('results/closing.json'))
        b = Beam(N=40)
        plot_release(d['release_sweep'], d['runs'], d['runs']['pulse_0.02']['t_off'], b.tstar * 1e3)
    elif len(sys.argv) > 1 and sys.argv[1] == 'ringing':
        ringing_check()
    else:
        main()
