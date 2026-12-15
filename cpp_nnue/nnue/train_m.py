"""Train the (768 -> H) x 2 -> 1 SCReLU network for quail.cpp on 36-byte records from conv.cpp.

Features (must match quail.cpp):
  white perspective: c*384 + p*64 + sq          (c: 0 white 1 black, p: PNBRQK, sq: a1 = 0)
  black perspective: (c^1)*384 + p*64 + (sq^56)
Mirroring: each side's view is flipped left-right (sq ^ 7) when that side's king is on files a-d.
out = W2[bucket] . [screlu(acc_stm), screlu(acc_other)] + b2[bucket], bucket = (pieces - 2) // 4 (0-7),
eval in cp = 400 * out.
Quantisation: W1 as int in [-46, 44] with scale S1 (one char each in the C++ file), S2 for W2.
Fake quantisation of W1 during the last part of training keeps the exported net as good as the float one.
"""
import argparse
import math
import time

import numpy as np
import torch

S1, S2, QMIN, QMAX = 64, 512, -46, 44
SCALE = 400.0


def decode(rec):
    """rec: uint8 [B, 36] on the device -> (white features, black features, stm, score_stm, result_stm)."""
    lo, hi = rec[:, :32] & 15, rec[:, :32] >> 4
    codes = torch.stack([lo, hi], dim=2).reshape(-1, 64).long()  # square i: byte i/2, nibble i&1
    stm = rec[:, 32].float()
    score = (rec[:, 33].int() | (rec[:, 34].int() << 8)).to(torch.int16).float()
    result = rec[:, 35].float() / 2
    sign = 1 - 2 * stm
    score_stm = score * sign
    result_stm = torch.where(stm > 0, 1 - result, result)

    def feats(c):
        oh = torch.nn.functional.one_hot(c, 13)[:, :, 1:].float()  # [B, 64, 12]
        return oh.permute(0, 2, 1).reshape(-1, 768)

    ar = torch.arange(64, device=rec.device)
    wk, bk = (codes == 6).float().argmax(1), (codes == 12).float().argmax(1)

    def mirrored(c, king):  # view flipped left-right when the viewer's king is on files a-d
        return c.gather(1, ar[None, :] ^ (7 * ((king % 8) < 4).long())[:, None])

    swapped = torch.where(codes > 0, (codes - 1 + 6) % 12 + 1, codes)
    black_view = swapped[:, ar ^ 56]
    bucket = (((codes > 0).sum(1) - 2) // 4).clamp(0, 7)
    return feats(mirrored(codes, wk)), feats(mirrored(black_view, bk)), stm, score_stm, result_stm, bucket


class Net(torch.nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(768, h) * 0.05)
        self.b1 = torch.nn.Parameter(torch.full((h,), 0.3))
        self.w2 = torch.nn.Parameter(torch.randn(8, 2 * h) * 0.05)
        self.b2 = torch.nn.Parameter(torch.zeros(8))
        self.fake_quant = False
        mask = torch.ones(768, 1)
        for c in range(2):  # pawns never stand on rank 1 or 8: those rows are not stored
            for sq in list(range(8)) + list(range(56, 64)):
                mask[c * 384 + sq] = 0
        self.register_buffer("mask", mask)

    def weight1(self):
        w = self.w1 * self.mask
        if self.fake_quant:
            w = w + (torch.round(w * S1).clamp(QMIN, QMAX) / S1 - w).detach()
        return w

    def forward(self, xw, xb, stm, bucket):
        w = self.weight1()
        aw, ab = xw @ w + self.b1, xb @ w + self.b1
        s = stm[:, None] > 0
        us, them = torch.where(s, ab, aw), torch.where(s, aw, ab)
        a = torch.cat([us, them], 1).clamp(0, 1) ** 2
        return (a * self.w2[bucket]).sum(1) + self.b2[bucket]

    def clip(self):
        with torch.no_grad():
            self.w1.clamp_((QMIN - 0.49) / S1, (QMAX + 0.49) / S1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--qat", type=float, default=0.3, help="fraction of epochs at the end with fake quantisation")
    ap.add_argument("--out", default="net.pt")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    recs = np.concatenate([np.fromfile(f, dtype=np.uint8).reshape(-1, 36) for f in args.data])
    n = len(recs)
    nval = max(n // 50, 1)  # last 2% (whole games stay together, the files are in game order)
    data = torch.from_numpy(recs).to(dev)
    train, val = data[: n - nval], data[n - nval:]
    print(f"positions {n:,} (train {n - nval:,}, val {nval:,}) device {dev}", flush=True)

    net = Net(args.hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / total)))

    def loss_on(batch):
        xw, xb, stm, score, result, bucket = decode(batch)
        target = args.lam * torch.sigmoid(score / SCALE) + (1 - args.lam) * result
        return ((torch.sigmoid(net(xw, xb, stm, bucket)) - target) ** 2).mean()

    def validate():
        with torch.no_grad():
            return sum(loss_on(val[i:i + 65536]).item() * len(val[i:i + 65536]) for i in range(0, len(val), 65536)) / len(val)

    t0 = time.time()
    for ep in range(args.epochs):
        net.fake_quant = ep >= args.epochs * (1 - args.qat)
        perm = torch.randperm(len(train), device=dev)
        tot = 0.0
        for i in range(steps_per_epoch):
            batch = train[perm[i * args.batch:(i + 1) * args.batch]]
            loss = loss_on(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            net.clip()
            tot += loss.item()
        print(f"epoch {ep + 1:3d}  train {tot / steps_per_epoch:.6f}  val {validate():.6f}  "
              f"{'quant ' if net.fake_quant else ''}{time.time() - t0:.0f}s", flush=True)
    net.fake_quant = True
    print(f"final val (quantised W1) {validate():.6f}", flush=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()} | {"hidden": args.hidden}, args.out)


if __name__ == "__main__":
    main()
