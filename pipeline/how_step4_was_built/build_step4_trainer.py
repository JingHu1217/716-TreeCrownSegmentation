"""Builds tool\\train_fusion_points_fine.py from Desmond's tool\\train_fusion_points.py by a fixed list of text
replacements (same style as make_point_trainer.py), so everything else (point rule, model, loss, schedule, split,
selection rule) is identical to the point runs. Jing Hu, 2026-11-18.

Adds four fusion kinds that fuse the two dates on SAM's FINE grids instead of the 0.8 m grid:
  avg_fine | concat_fine | diff_fine | taf_fine | attn_fine     (+ --aux 0.1 with taf_fine = "Temporal Affinity + teaching")
  fine grids: 0.2 m (256 x 256, 32 numbers per spot) and 0.4 m (128 x 128, 64 numbers per spot)
  the 0.8 m grid stays Sept 2 only, so the only difference to the coarse runs is WHERE the dates are fused
  formulas (per fine grid, h2 = Sept 2, h28 = Sept 28; W = 1x1 layer starting at zero):
    avg_fine    : (h2 + h28) / 2
    concat_fine : h2 + W[h2, h28]
    diff_fine   : h2 + W[h2, |h28 - h2|]
    taf_fine    : c = normalise(P(h28 - h2)); a_k = c . c_k for 24 neighbours (1, 2, 4 cells away in 8 directions:
                  0.2/0.4/0.8 m on the 0.2 m grid, 0.4/0.8/1.6 m on the 0.4 m grid); h2 + W[h2, h28, a_1..a_24]
    attn_fine   : w = softmax(S[h2, h28]) per spot; h2 + g (w2 h2 + w28 h28 - h2), g starts at 0
    taf_fine + --aux : extra loss on the fine affinity maps: neighbours in the same crown -> 1, different crowns -> 0
Usage (from the repo folder):
  python tool\\make_point_trainer.py tool\\base     (builds train_fusion_points.py from the original train_fusion.py)
  python tool\\make_fine_trainer.py                 (builds train_fusion_points_fine.py)
"""
import io, os

here = os.path.dirname(os.path.abspath(__file__))
s = io.open(os.path.join(here, "train_fusion_points.py"), encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


# 1. new fusion kinds: layers for the two fine grids
rep('''                nn.init.zeros_(self.mix_hr.weight); nn.init.zeros_(self.mix_hr.bias)
''', '''                nn.init.zeros_(self.mix_hr.weight); nn.init.zeros_(self.mix_hr.bias)
        elif kind.endswith("_fine"):                           # fuse on SAM's fine grids: 0.2 m (32 ch), 0.4 m (64 ch)
            base = kind[:-5]
            self.offsets = [(dy * d, dx * d) for d in (1, 2, 4) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
            self.fine = nn.ModuleList()
            for C_ in (32, 64):
                m = nn.Module()
                if base == "attn":
                    m.score = nn.Sequential(nn.Conv2d(2 * C_, C_ // 2, 1), nn.GELU(), nn.Conv2d(C_ // 2, 2, 1))
                    m.gate = nn.Parameter(torch.zeros(1))
                if base == "taf":
                    m.proj = nn.Sequential(nn.Conv2d(C_, C_ // 2, 1), nn.GroupNorm(8, C_ // 2), nn.GELU(), nn.Conv2d(C_ // 2, C_ // 2, 1))
                if base not in ("avg", "attn"):
                    m.mix = nn.Conv2d(2 * C_ + (len(self.offsets) if base == "taf" else 0), C_, 1)
                    nn.init.zeros_(m.mix.weight); nn.init.zeros_(m.mix.bias)
                self.fine.append(m)
''')

# 2. the fine-grid fusion itself
rep('''    def forward(self, e1, e2=None):
''', '''    def fuse_fine(self, h1, h2, level):
        """*_fine kinds: fuse the two dates on one fine grid (level 0 = 0.2 m, level 1 = 0.4 m)."""
        base = self.kind[:-5]; m = self.fine[level]
        if base == "avg": return (h1 + h2) / 2
        if base == "concat": return h1 + m.mix(torch.cat([h1, h2], 1))
        if base == "diff": return h1 + m.mix(torch.cat([h1, (h2 - h1).abs()], 1))
        if base == "attn":
            w = torch.softmax(m.score(torch.cat([h1, h2], 1)), 1)
            return h1 + m.gate * (w[:, :1] * h1 + w[:, 1:] * h2 - h1)
        d = F.normalize(m.proj(h2 - h1), dim=1)                       # change vector per spot
        p = 4; dp = F.pad(d, (p, p, p, p), mode="replicate"); H, W = d.shape[-2:]
        A = torch.cat([(d * dp[:, :, p + dy:p + dy + H, p + dx:p + dx + W]).sum(1, keepdim=True)
                       for dy, dx in self.offsets], 1)               # 24 "did I change like you?" maps
        if level == 0: self.last_A = []
        self.last_A.append(A)                                         # kept for the optional teaching loss (--aux)
        return h1 + m.mix(torch.cat([h1, h2, A], 1))

    def forward(self, e1, e2=None):
''')

# 3. the 0.8 m grid stays Sept 2 only for *_fine kinds
rep('''        if k == "none": return e1, None
''', '''        if k == "none": return e1, None
        if k.endswith("_fine"): return e1, None
''')

# 4. apply the fine fusion where the fine grids enter the head
rep('''    return e1, e2, f[a.main]["hr0"].to(DEV), hr1
''', '''    hr0 = f[a.main]["hr0"].to(DEV)
    if a.fusion.endswith("_fine"):
        hr0 = fusion.fuse_fine(hr0.float()[None], f[a.second]["hr0"].to(DEV).float()[None], 0)[0]
        hr1 = fusion.fuse_fine(hr1.float()[None], f[a.second]["hr1"].to(DEV).float()[None], 1)[0]
    return e1, e2, hr0, hr1
''')

# 5. teaching loss (--aux) on the fine affinity maps
rep('''    emb, A = fusion(e1, e2)
''', '''    emb, A = fusion(e1, e2)
    if a.fusion.endswith("_fine"): A = getattr(fusion, "last_A", None)
''')
rep('''def affinity_loss(A, cid):
''', '''def fine_affinity_loss(As, cid):
    """*_fine + --aux: on each fine grid, neighbouring spots inside labelled crowns: same crown -> 1, different -> 0."""
    losses = []
    for A in As:
        S = A.shape[-1]; c = F.interpolate(cid[None, None].float(), size=(S, S), mode="nearest")[0, 0].long()
        cp = F.pad(c, (4, 4, 4, 4), value=0)
        for k, (dy, dx) in enumerate(fusion.offsets):
            nb = cp[4 + dy:4 + dy + S, 4 + dx:4 + dx + S]; ok = (c > 0) & (nb > 0)
            if ok.any():
                target = (c == nb)[ok].float(); pred = ((A[0, k].float() + 1) / 2).clamp(1e-4, 1 - 1e-4)[ok]
                losses.append(F.binary_cross_entropy(pred, target))
    return torch.stack(losses).mean() if losses else As[0].sum() * 0

def affinity_loss(A, cid):
''')
rep('''                loss = loss + a.aux * affinity_loss(A.float(), cid_gpu)
''', '''                loss = loss + a.aux * (fine_affinity_loss(A, cid_gpu) if a.fusion.endswith("_fine")
                                       else affinity_loss(A.float(), cid_gpu))
''')

# 6. --clicks anywhere (Nov 30): training clicks anywhere inside the crown, not only its inner part
#    (automatic mode clicks on a grid, so many clicks land near a crown's edge; default "inner" = unchanged)
rep('''ap.add_argument("--prompt", default="point", choices=["point", "box"])
''', '''ap.add_argument("--prompt", default="point", choices=["point", "box"])
ap.add_argument("--clicks", default="inner", choices=["inner", "anywhere"], help="where training clicks fall inside a crown")
''')
rep('''                         inner=[inner_pixels(cid == c)[1] for c in ids] if POINT and split == "train" else None))
''', '''                         inner=[(inner_pixels(cid == c)[1] if a.clicks == "inner" else
                                 np.stack(np.nonzero(cid == c)[::-1], 1).astype(np.int16)) for c in ids]
                               if POINT and split == "train" else None))
''')
rep('''log(f"run {a.name}: fusion={a.fusion} dates={dates} device={DEV} prompt={a.prompt}")
''', '''log(f"run {a.name}: fusion={a.fusion} dates={dates} device={DEV} prompt={a.prompt} clicks={a.clicks}")
''')

head = ('# GENERATED by tool\\make_fine_trainer.py from tool\\train_fusion_points.py. Do not edit by hand; edit the generator.\n'
        '# Only change: fusion kinds avg_fine | concat_fine | diff_fine | taf_fine | attn_fine (fusion on the 0.2 m and 0.4 m grids).\n')
out = os.path.join(here, "train_fusion_points_fine.py")
io.open(out, "w", encoding="utf-8", newline="\n").write(head + s)
print("wrote", out)
