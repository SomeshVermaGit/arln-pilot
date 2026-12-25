import argparse, json, math, os, sys, time, glob
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arln import ARLN, Dense, sample_passes, count_params

p = argparse.ArgumentParser()
p.add_argument('--task', default='code')
p.add_argument('--model', default='gatemem')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', type=int, default=1500)
p.add_argument('--bs', type=int, default=16)
p.add_argument('--d', type=int, default=96)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--out', default='results')
p.add_argument('--threads', type=int, default=1)
args = p.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)

# ---------------- data ----------------
if args.task == 'code':
    files = sorted(glob.glob('/usr/lib/python3.13/*.py'))
    tr = b''.join(open(f, 'rb').read() for i, f in enumerate(files) if i % 10 != 0)
    va = b''.join(open(f, 'rb').read() for i, f in enumerate(files) if i % 10 == 0)
    tr = torch.frombuffer(bytearray(tr), dtype=torch.uint8).long()
    va = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()
    T, L, vin, vout = 128, 32, 256, 256

    def batch(src, bs, g):
        ix = torch.randint(0, len(src) - T - 1, (bs,), generator=g)
        xy = torch.stack([src[i:i + T + 1] for i in ix])
        return xy[:, :-1], xy[:, 1:]
else:  # parity: output = running XOR of the bits so far
    T, L, vin, vout = 32, 8, 2, 2

    def batch(_, bs, g, T=T):
        x = torch.randint(0, 2, (bs, T), generator=g)
        return x, x.cumsum(1) % 2
    tr = va = None

# ---------------- model ----------------
cfg = dict(code=dict(L=32), parity=dict(L=8))[args.task]
m = args.model
if m == 'dense6':
    model = Dense(vin, vout, d=args.d, n=6)
elif m == 'dense20':
    model = Dense(vin, vout, d=args.d, n=20)
else:
    opts = dict(loop=dict(gate=False, mem=False), gate=dict(gate=True, mem=False), mem=dict(gate=False, mem=True),
                gatemem=dict(gate=True, mem=True), delta=dict(gate=True, mem=True, delta='basis'),
                film=dict(gate=True, mem=True, delta='film'), perpass=dict(gate=True, mem=True, perpass=20))[m]
    model = ARLN(vin, vout, d=args.d, L=cfg['L'], **opts)
recurrent = not m.startswith('dense')
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
g = torch.Generator().manual_seed(1000 + args.seed)
gN = torch.Generator().manual_seed(2000 + args.seed)

t0 = time.time()
model.train()
for step in range(args.steps):
    lr = args.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
    for pg in opt.param_groups:
        pg['lr'] = lr
    x, y = batch(tr, args.bs, g)
    if recurrent:
        N = sample_passes(8, 20, gN)
        logits, info = model(x, N=N, k_grad=4, aux=N >= 2)
        loss = F.cross_entropy(logits.reshape(-1, vout), y.reshape(-1))
        if info['aux_logits'] is not None:
            la = F.cross_entropy(info['aux_logits'].reshape(-1, vout), y.reshape(-1))
            loss = loss + 0.3 * la + 0.1 * F.relu(loss - la)
    else:
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vout), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 250 == 0:
        print(f'{m} step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
train_time = time.time() - t0

# ---------------- eval ----------------
model.eval()
res = dict(task=args.task, model=m, seed=args.seed, steps=args.steps, params=count_params(model),
           train_seconds=round(train_time))
ge = torch.Generator().manual_seed(12345)
torch.manual_seed(999)
with torch.no_grad():
    if args.task == 'code':
        xs, ys = zip(*[batch(va, 32, ge) for _ in range(8)])  # 256 fixed windows
        def evalN(**kw):
            tot, half = 0.0, 0.0
            used = []
            for x, y in zip(xs, ys):
                lg, info = model(x, **kw)
                ce = F.cross_entropy(lg.reshape(-1, vout), y.reshape(-1), reduction='none').view(x.shape)
                tot += ce.mean().item()
                half += ce[:, T // 2:].mean().item()
                if 'passes_used' in info:
                    used.append(info['passes_used'].mean().item())
            n = len(xs)
            out = dict(bpb=tot / n / math.log(2), bpb_second_half=half / n / math.log(2))
            if used:
                out['mean_passes'] = sum(used) / len(used)
            return out
        if recurrent:
            res['by_N'] = {N: evalN(N=N) for N in [1, 2, 4, 8, 16, 32]}
            res['exit'] = {str(eps): evalN(N=16, exit_eps=eps) for eps in [5e-4, 2e-3]}
        else:
            res['dense'] = evalN()
    else:
        def acc(Tt, **kw):
            gg = torch.Generator().manual_seed(777)
            tok, seq = 0.0, 0.0
            for _ in range(4):
                x, y = batch(None, 64, gg, T=Tt)
                lg, _ = model(x, **kw)
                ok = (lg.argmax(-1) == y).float()
                tok += ok.mean().item()
                seq += ok.min(1).values.mean().item()
            return dict(token_acc=tok / 4, seq_acc=seq / 4)
        if recurrent:
            res['by_T_N'] = {f'{Tt}_{N}': acc(Tt, N=N) for Tt in [32, 64, 128] for N in [8, 16, 32]}
        else:
            res['by_T'] = {str(Tt): acc(Tt) for Tt in [32, 64, 128]}
os.makedirs(args.out, exist_ok=True)
fn = os.path.join(args.out, f'{args.task}_{m}_s{args.seed}.json')
json.dump(res, open(fn, 'w'), indent=1)
print('saved', fn, json.dumps(res)[:400], flush=True)
