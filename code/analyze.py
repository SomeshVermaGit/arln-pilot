"""Turn results/*.json into hypothesis verdicts (pilot scale). Rule: a hypothesis passes only if its
pre-set threshold is met on the 3-seed mean AND the comparison goes the same way in every seed."""
import glob, json, statistics as st, sys

R = {}
for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else 'results') + '/*.json'):
    r = json.load(open(f))
    R[(r['task'], r['model'], r['seed'])] = r
seeds = [0, 1, 2]
models = ['dense6', 'dense20', 'loop', 'gate', 'mem', 'gatemem', 'delta', 'film', 'perpass']


def code(m, s, key='bpb', N='8'):
    r = R[('code', m, s)]
    return r['dense'][key] if m.startswith('dense') else r['by_N'][N][key]


def ms(xs):
    return f"{st.mean(xs):.4f} ± {st.stdev(xs):.4f}" if len(xs) > 1 else f"{xs[0]:.4f}"


out = {}
print('## Code modelling, bits per byte at 8 passes (lower is better)')
print('| Model | Params | bpb | 2nd-half bpb |')
for m in models:
    if all(('code', m, s) in R for s in seeds):
        print(f"| {m} | {R[('code', m, 0)]['params']:,} | {ms([code(m, s) for s in seeds])} | "
              f"{ms([code(m, s, 'bpb_second_half') for s in seeds])} |")

print('\n## bpb by pass count (gatemem, loop)')
for m in ['loop', 'gate', 'mem', 'gatemem', 'delta']:
    if all(('code', m, s) in R for s in seeds):
        print(m, {N: round(st.mean(code(m, s, N=N) for s in seeds), 4) for N in ['1', '2', '4', '8', '16', '32']})


def verdict(name, ok_mean, per_seed, detail):
    v = 'PASS' if ok_mean and all(per_seed) else 'FAIL'
    out[name] = dict(verdict=v, detail=detail)
    print(f'{name}: {v} | {detail}')


print('\n## Verdicts')
try:
    g = [(code('dense6', s) - code('gatemem', s)) / code('dense6', s) for s in seeds]
    verdict('H1', st.mean(g) >= 0.03, [x > 0 for x in g], f'gain vs dense6 {100*st.mean(g):.2f}% (need >= 3%), per seed {[round(100*x,2) for x in g]}')
    g = [(code('gatemem', s) - code('dense20', s)) / code('dense20', s) for s in seeds]
    pr = R[('code', 'gatemem', 0)]['params'] / R[('code', 'dense20', 0)]['params']
    verdict('H2', st.mean(g) <= 0.05 and pr < 0.5, [x <= 0.05 for x in g], f'gap to dense20 {100*st.mean(g):.2f}% (need <= 5%), param ratio {pr:.2f} (need < 0.5)')
    parts = {}
    for m in ['gate', 'mem', 'gatemem']:
        parts[m] = [code('loop', s) - code(m, s) for s in seeds]
    over = [code('gatemem', s, N='32') - code('gatemem', s, N='8') for s in seeds]
    ok = all(st.mean(v) > 0 for v in parts.values()) and st.mean(over) <= 0
    verdict('H3', ok, [x > 0 for v in parts.values() for x in v] + [x <= 0 for x in over],
            'bpb gain over plain loop: ' + ', '.join(f'{m} {st.mean(v):+.4f}' for m, v in parts.items())
            + f'; N=32 minus N=8 for gatemem {st.mean(over):+.4f} (need <= 0)')
    k = 'bpb_second_half'
    comps = {m: [code(m, s, k) - code('delta', s, k) for s in seeds] for m in ['gatemem', 'film', 'perpass']}
    verdict('H4', all(st.mean(v) > 0 for v in comps.values()), [x > 0 for v in comps.values() for x in v],
            'continuation bpb advantage of Delta over: ' + ', '.join(f'{m} {st.mean(v):+.4f}' for m, v in comps.items()))
    sav, dl = [], []
    for s in seeds:
        e = R[('code', 'gatemem', s)]['exit']['0.0005']
        f16 = code('gatemem', s, N='16')
        sav.append(1 - e['mean_passes'] / 16)
        dl.append((e['bpb'] - f16) / f16)
    verdict('H5', st.mean(sav) >= 0.30 and st.mean(dl) <= 0.01, [a >= 0.3 and b <= 0.01 for a, b in zip(sav, dl)],
            f'passes saved {100*st.mean(sav):.1f}% (need >= 30%), quality change {100*st.mean(dl):+.2f}% (need <= +1%); router comparison not run')
    e2 = [R[('code', 'gatemem', s)]['exit']['0.002'] for s in seeds]
    out['H5_eps_0.002'] = dict(mean_passes=st.mean(x['mean_passes'] for x in e2), bpb=st.mean(x['bpb'] for x in e2))
except KeyError as ex:
    print('missing', ex)
out['H6'] = dict(verdict='NOT TESTED', detail='needs the pathway library and a domain stream; outside this pilot')
out['H7'] = dict(verdict='NOT TESTED', detail='needs the controller on three devices; outside this pilot')

print('\n## Parity (running XOR), sequence accuracy')
for m in models:
    if all(('parity', m, s) in R for s in seeds):
        r0 = R[('parity', m, 0)]
        if m.startswith('dense'):
            row = {T: ms([R[('parity', m, s)]['by_T'][T]['seq_acc'] for s in seeds]) for T in ['32', '64', '128']}
        else:
            row = {k: ms([R[('parity', m, s)]['by_T_N'][k]['seq_acc'] for s in seeds]) for k in r0['by_T_N']}
        print(m, row)
json.dump(out, open('verdicts.json', 'w'), indent=1)
