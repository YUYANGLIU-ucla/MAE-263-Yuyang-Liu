"""
convergence_final.py -- time-step and mesh convergence of the final design
(results/search_final.json) with the final evaluation (pulse closing, trapezoidal rule).
    python convergence_final.py        (about 4 minutes)
Writes results/convergence_final.txt/.json and figures/val_convergence_final.pdf/png.
MAE 263F (Fall 2026), Yuyang Liu.
"""
import json
import time
import numpy as np
from beam import Beam
from snap import buckle, trigger
from closing import close
from design import evaluate_final, DELTA
from plotstyle import plt, save, BLUE, ORANGE, AQUA, INK, MUTED

t0 = time.time()
eps, s_a, l_a = json.load(open('results/search_final.json'))['x']
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


log(f'final design: eps = {eps:.5f}, s_a = {s_a:.4f}, l_a = {l_a:.4f}')

# ---------------------------------------------------------------- time step (N = 40)
beam = Beam(N=40)
qo = buckle(beam, eps)[0]
trs = [trigger(beam, qo, s_a, l_a, sign=s) for s in (+1.0, -1.0)]
tr = min([t for t in trs if t['kcrit'] is not None], key=lambda t: t['W_act'])
k0 = beam.kappa0(s_a, l_a, tr['sign'] * (1 + DELTA) * tr['kcrit'] / beam.L)
fracs = np.array([1 / 1000, 1 / 2000, 1 / 4000, 1 / 8000, 1 / 16000])
rows_dt = []
for f in fracs:
    r = close(beam, qo, k0, mode='pulse', dt_frac=f, t_max=1.5, stop_when_safe=True)
    rows_dt.append((f, r['t_end_stroke'] * beam.tstar * 1e3, max(tr['strain'], r['peak_strain']) * 100, r['E_res_off']))
rows_dt = np.array(rows_dt)
log('\nTIME STEP (N = 40, pulse closing, trapezoidal rule)')
log('   dt/t*      t_close [ms]   largest strain [%]   E_res at switch-off [barrier]')
for f, tc, st, er in rows_dt:
    log(f'   1/{1/f:<7.0f}  {tc:.4f}         {st:.4f}               {er:.4f}')
ref = rows_dt[-1]
log('   difference of dt = t*/4000 to t*/16000: t_close %+.2f%%, strain %+.2f%%' %
    ((rows_dt[2, 1] / ref[1] - 1) * 100, (rows_dt[2, 2] / ref[2] - 1) * 100))

# ---------------------------------------------------------------- mesh (dt = t*/4000)
log('\nMESH (dt = t*/4000)')
log('   N    kcrit L   W_act [mJ]  F_hold [N]  strain [%]  t_close [ms]')
Ns = [20, 40, 80, 160]
rows = []
for N in Ns:
    r = evaluate_final(Beam(N=N), eps, s_a, l_a)
    rows.append((N, r['kcrit'], r['W_act'] * 1e3, r['F_hold'], r['strain'] * 100, r['t_close'] * 1e3))
    log('   %3d  %.4f    %.4f      %.4f      %.4f      %.3f' % rows[-1])
rows = np.array(rows)
d40 = (rows[1, 1:] / rows[-1, 1:] - 1) * 100
log('   N = 40 vs 160: kcrit %+.2f%%, W_act %+.2f%%, F_hold %+.2f%%, strain %+.2f%%, t_close %+.2f%%' % tuple(d40))
log(f'\ntotal time {time.time() - t0:.0f} s')
with open('results/convergence_final.txt', 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
json.dump(dict(dt=rows_dt.tolist(), mesh=rows.tolist()), open('results/convergence_final.json', 'w'), indent=1)

# ---------------------------------------------------------------- figure
# (a) time step at N = 40, (b) mesh at dt = t*/4000; values relative to the finest run
style = dict(t_close=(BLUE, 'o', '-'), strain=(ORANGE, 's', '--'), kcrit=(INK, 'D', '-.'),
             W=(AQUA, '^', ':'), F=(MUTED, 'v', '-'))
fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.3))
for key, j, lab in (('t_close', 1, r'$t_{\rm close}$'), ('strain', 2, 'largest strain')):
    c_, mk, ls = style[key]
    ax[0].semilogx(fracs, rows_dt[:, j] / ref[j], color=c_, marker=mk, ls=ls, label=lab)
ax[0].invert_xaxis()
ax[0].axhline(1.0, color=MUTED, lw=0.5)
ax[0].set_xlabel(r'Time step, $\Delta t/t^*$ [–]'); ax[0].set_ylabel(r'Normalized value, $X/X_{\rm ref}$ [–]')
ax[0].legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)
ax[0].set_title('(a) time step, $N = 40$', loc='left', fontsize=8)
for key, j, lab in (('kcrit', 1, r'trigger $\bar\kappa_{\rm trig}$'), ('W', 2, r'work $W_{\rm act}$'),
                    ('F', 3, r'holding $F_{\rm hold}$'), ('strain', 4, 'largest strain'), ('t_close', 5, r'$t_{\rm close}$')):
    c_, mk, ls = style[key]
    ax[1].semilogx(rows[:, 0], rows[:, j] / rows[-1, j], color=c_, marker=mk, ls=ls, label=lab, base=2)
ax[1].axhline(1.0, color=MUTED, lw=0.5)
ax[1].set_xticks(Ns); ax[1].set_xticklabels([str(n) for n in Ns]); ax[1].minorticks_off()
ax[1].set_xlabel('Number of edges, $N$ [–]'); ax[1].set_ylabel(r'Normalized value, $X/X_{\rm ref}$ [–]')
ax[1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7, labelspacing=0.3)
ax[1].set_title(r'(b) mesh, $\Delta t = t^*/4000$', loc='left', fontsize=8)
fig.tight_layout(h_pad=0.8)
save(fig, 'val_convergence_final')
