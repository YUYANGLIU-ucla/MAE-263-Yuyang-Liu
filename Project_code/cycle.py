"""
cycle.py -- reopening and the effect of the actuators' own stiffness.
MAE 263F (Fall 2026), Yuyang Liu.

    python cycle.py          (about 4 minutes; run after `python design.py search_final`)
    -> results/cycle.json, results/cycle.txt, figures/cycle_*.pdf/png

A one-directional actuator (for example an SMA wire bonded to one face) bends the
strip one way only, so a second patch on the opposite face is needed to reopen the
gripper.  Patch A sits at s_a and closes the gripper; patch B sits at 1 - s_a on the
opposite face (opposite sign of the command) and reopens it.  Reflecting the strip
about the clamp line and about its midpoint maps the closing by A onto the opening
by B, so both actions should cost the same; the simulation checks this.

The patches are bonded layers, so they also stiffen the strip where they sit.  This is
modelled by raising the bending stiffness under each patch by the factor (1 + alpha).
"""
import json
import time
import numpy as np
from beam import Beam, energy
from snap import buckle, trigger, relax, mirror
from closing import close, barrier_energy, ZETA
from design import DELTA, evaluate_final, feasible_final


def full_cycle(beam, eps, s_a, l_a, zeta=ZETA, record=True):
    """Open -> closed with patch A, then closed -> open with patch B (pulse commands)."""
    qo, _ = buckle(beam, eps)
    out = {}
    # closing with patch A (the sign with less work, as in evaluate_final)
    trs = [trigger(beam, qo, s_a, l_a, sign=s) for s in (+1.0, -1.0)]
    trA = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
    k0A = beam.kappa0(s_a, l_a, trA['sign'] * (1 + DELTA) * trA['kcrit'] / beam.L)
    rA = close(beam, qo, k0A, mode='pulse', zeta=zeta, t_max=3.0, stop_when_safe=False, record=record)
    qc = relax(beam, rA['q'])[0]                          # settled closed state, actuator off
    # opening with patch B at 1 - s_a, opposite face (opposite sign)
    trB = trigger(beam, qc, 1 - s_a, l_a, sign=-trA['sign'])
    trB_same = trigger(beam, qc, 1 - s_a, l_a, sign=trA['sign'])     # same face: should fail
    k0B = beam.kappa0(1 - s_a, l_a, trB['sign'] * (1 + DELTA) * trB['kcrit'] / beam.L)
    rB = close(beam, qc, k0B, mode='pulse', zeta=zeta, t_max=3.0, stop_when_safe=False, record=record)
    qo2 = relax(beam, rB['q'])[0]
    out.update(
        kcrit_A=trA['kcrit'], kcrit_B=trB['kcrit'], W_A=trA['W_act'], W_B=trB['W_act'],
        sign_A=trA['sign'], sign_B=trB['sign'], B_same_face_kcrit=trB_same['kcrit'],
        t_stroke_A=rA['t_end_stroke'] * beam.tstar, t_stroke_B=rB['t_end_stroke'] * beam.tstar,
        strain_A=max(trA['strain'], rA['peak_strain']), strain_B=max(trB['strain'], rB['peak_strain']),
        closed_vs_mirror=np.max(np.abs(qc - mirror(beam, qo))) / beam.L,
        reopened_vs_open=np.max(np.abs(qo2 - qo)) / beam.L,
        hist_A=rA.get('hist'), hist_B=rB.get('hist'), w0=beam.ymid(qo))
    return out


def main():
    from plotstyle import plt, save, BLUE, ORANGE, AQUA, INK, MUTED
    t0 = time.time()
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    sr = json.load(open('results/search_final.json'))
    eps, s_a, l_a = sr['x']
    log(f'final design: eps={eps:.5f}, s_a={s_a:.4f}, l_a={l_a:.4f}; patch B at {1-s_a:.4f} on the opposite face')

    # ---- 1. symmetric open-close-open cycle without patch stiffness
    beam = Beam(N=40)
    ms = beam.tstar * 1e3
    c = full_cycle(beam, eps, s_a, l_a)
    log('\n1. OPEN-CLOSE-OPEN CYCLE (alpha = 0, zeta = 0.02, pulse commands)')
    log(f'   trigger   A {c["kcrit_A"]:.5f}, B {c["kcrit_B"]:.5f} (x 1/L);  sign A {c["sign_A"]:+.0f}, B {c["sign_B"]:+.0f}')
    log(f'   work      A {c["W_A"]*1e3:.6f} mJ, B {c["W_B"]*1e3:.6f} mJ  (relative difference {abs(c["W_A"]-c["W_B"])/c["W_A"]:.1e})')
    log(f'   stroke    A {c["t_stroke_A"]*1e3:.3f} ms, B {c["t_stroke_B"]*1e3:.3f} ms')
    log(f'   strain    A {c["strain_A"]*100:.4f}%, B {c["strain_B"]*100:.4f}%')
    log(f'   closed state vs mirror of open state: max difference {c["closed_vs_mirror"]:.1e} L; '
        f'reopened vs initial open state: {c["reopened_vs_open"]:.1e} L')
    log(f'   patch B driven from the same face as A (sign {c["sign_A"]:+.0f}): '
        + ('cannot reopen (no instability up to kbar L = 40)' if c['B_same_face_kcrit'] is None
           else f'trigger {c["B_same_face_kcrit"]:.3f}'))

    # ---- 2. passive stiffness of the two patches
    log('\n2. PASSIVE PATCH STIFFNESS (both patches stiffen the strip by 1 + alpha)')
    log('   alpha  F_hold [N]  kcrit L   W_act [mJ]  strain [%]  t_close [ms]  switched  feasible')
    rows = []
    for alpha in (0.0, 0.25, 0.5, 1.0, 2.0):
        b = Beam(N=40)
        b.add_patch_stiffness([(s_a, l_a), (1 - s_a, l_a)], alpha)
        r = evaluate_final(b, eps, s_a, l_a)
        rows.append((alpha, r['F_hold'], r['kcrit'], r['W_act'], r['strain'], r['t_close'], r['switched'],
                     float(feasible_final(r))))
        log('   %4.2f   %.4f      %.4f    %.4f      %.3f       %.2f          %d         %d' %
            (alpha, r['F_hold'], r['kcrit'], r['W_act'] * 1e3, r['strain'] * 100, r['t_close'] * 1e3,
             r['switched'], feasible_final(r)))
    rows = np.array(rows)

    # ---- 3. cycle with stiff patches (alpha = 1): symmetry still holds
    b1 = Beam(N=40)
    b1.add_patch_stiffness([(s_a, l_a), (1 - s_a, l_a)], 1.0)
    c1 = full_cycle(b1, eps, s_a, l_a, record=False)
    log(f'\n3. CYCLE WITH alpha = 1: work A {c1["W_A"]*1e3:.5f} mJ, B {c1["W_B"]*1e3:.5f} mJ '
        f'(relative difference {abs(c1["W_A"]-c1["W_B"])/c1["W_A"]:.1e}); reopened vs open {c1["reopened_vs_open"]:.1e} L')

    json.dump(dict(design=dict(eps=eps, s_a=s_a, l_a=l_a),
                   cycle={k: v for k, v in c.items() if not k.startswith('hist')},
                   cycle_alpha1={k: v for k, v in c1.items() if not k.startswith('hist')},
                   stiffness=rows.tolist()),
              open('results/cycle.json', 'w'), indent=1, default=float)

    # ---- figure: the cycle
    HA, HB = c['hist_A'], c['hist_B']
    tA = HA[:, 0] * ms
    tB = (HB[:, 0] + HA[-1, 0]) * ms
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 1.9))
    ax.plot(tA, HA[:, 1], color=BLUE, lw=1.0, label='closing by patch A')
    ax.plot(tB, HB[:, 1], color=ORANGE, lw=1.0, ls='--', label='reopening by patch B')
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlabel('Time, $t$ [ms]'); ax.set_ylabel('Midpoint height, $w/w_0$ [–]')
    ax.set_ylim(-1.5, 1.9)
    ax.legend(loc='upper center', ncol=2, fontsize=7, handlelength=2.0)
    fig.tight_layout()
    save(fig, 'cycle_open_close_open')
    log(f'\ntotal time {time.time() - t0:.0f} s')
    with open('results/cycle.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
