"""python export_loma.py LOMA_SRC OUT     LoMa-B64 as four ONNX files for App/loma.cpp. LOMA_SRC: the src folder of github.com/davnords/LoMa.

loma_find.onnx      photo -> the detector's four maps, from coarse to fine. App/loma.cpp enlarges and adds them, because Core ML has no bicubic enlargement.
loma_describe.onnx  photo -> 64 numbers per pixel
loma_match_3.onnx, loma_match_9.onnx   points and their numbers -> scores of all pairs, after 3 and after 9 layers
Sizes are left open and named, so that the app can fix them for Core ML."""
import sys, pathlib; sys.path.insert(0, sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
import torch, torch.nn.functional as F
from dataclasses import replace; from loma import LoMa, LoMaB64
torch.set_grad_enabled(False)
class Find(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.d = m._detector
    def forward(s, image):
        f, sizes = s.d.encoder(s.d.normalizer(image)); context = None; out = []
        for i, (x, scale) in enumerate(zip(reversed(f), ("8", "4", "2", "1"))):
            d, context = s.d.decoder(x, context=context, scale=scale); out.append(d)
            if i < 3: context = F.interpolate(context, scale_factor=2., mode="bilinear", align_corners=False)
        return tuple(out)
class Describe(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.d = m._descriptor
    def forward(s, image):
        mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1); f, _ = s.d.encoder((image - mean) / std); context, out = None, 0
        for i, (x, scale) in enumerate(zip(reversed(f), s.d.decoder.scales)):
            d, context = s.d.decoder(x, scale=scale, context=context); out = out + d; up = lambda q: F.interpolate(q, scale_factor=2., mode="bilinear", align_corners=False)
            if i < 3: out, context = up(out), up(context)
        return out
class Match(torch.nn.Module):
    """The authors' matcher with every shape spelled out; one pair at a time."""
    def __init__(s, m): super().__init__(); s.m = m
    def turn(s, e, t): x = t.reshape(1, 4, -1, 32, 2); return t * e[0] + torch.stack((-x[..., 1], x[..., 0]), -1).reshape(1, 4, -1, 64) * e[1]
    def place(s, p): q = s.m.posenc.Wr(p); return tuple(torch.stack((f(q), f(q)), -1).reshape(1, 1, -1, 64) for f in (torch.cos, torch.sin))
    def look(s, q, k, v): return ((q @ k.transpose(2, 3) / 8.).softmax(-1) @ v).transpose(1, 2).reshape(1, -1, 256)
    def own(s, l, x, e): w = l.Wqkv(x).reshape(1, -1, 4, 64, 3).permute(0, 2, 1, 3, 4); return x + l.ffn(torch.cat((x, l.out_proj(s.look(s.turn(e, w[..., 0]), s.turn(e, w[..., 1]), w[..., 2]))), -1))
    def forward(s, pa, da, pb, db):
        m = s.m; a, b = m.input_proj(da), m.input_proj(db); ea, eb = s.place(pa), s.place(pb); heads = lambda t: t.reshape(1, -1, 4, 64).transpose(1, 2)
        for t in m.transformers[:m.cfg.n_layers]:
            a, b, c = s.own(t.self_attn, a, ea), s.own(t.self_attn, b, eb), t.cross_attn; ka, kb, va, vb = heads(c.to_qk(a)), heads(c.to_qk(b)), heads(c.to_v(a)), heads(c.to_v(b))
            a, b = a + c.ffn(torch.cat((a, c.to_out(s.look(ka, kb, vb))), -1)), b + c.ffn(torch.cat((b, c.to_out(s.look(kb, ka, va))), -1))
        q = m.log_assignment[m.cfg.n_layers - 1]; z = q.final_proj(a) @ q.final_proj(b).transpose(1, 2) / 16.
        return z.softmax(2) * z.softmax(1)
def plain(m):  # ordinary 32-bit numbers
    for x in m.modules():
        if hasattr(x, "amp"): x.amp = False
    return m.eval()
if __name__ == "__main__":
    net = lambda n: plain(LoMa(replace(LoMaB64(), compile=False, mp=False, num_keypoints=512, n_layers=n))); m = net(9); go = lambda f, x, name, **k: torch.onnx.export(f.eval(), x, str(OUT / name), opset_version=18, dynamo=False, do_constant_folding=True, **k)
    x = torch.rand(1, 3, 320, 240)
    go(Find(m), (x,), "loma_find.onnx", input_names=["image"], output_names=["d8", "d4", "d2", "d1"], dynamic_axes={"image": {2: "h", 3: "w"}})
    go(Describe(m), (x,), "loma_describe.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {2: "h", 3: "w"}})
    p, d = (lambda n: (torch.rand(1, n, 2) * 2 - 1, F.normalize(torch.rand(1, n, 64), dim=-1))), None; (pa, da), (pb, db) = p(512), p(500)
    for n in (3, 9): go(Match(net(n)), (pa, da, pb, db), f"loma_match_{n}.onnx", input_names=["pa", "da", "pb", "db"], output_names=["scores"], dynamic_axes=dict(pa={1: "n"}, da={1: "n"}, pb={1: "m"}, db={1: "m"}))
    import onnxruntime as o, numpy as np
    for f, q in (("loma_find", (Find(m), (x[..., :224, :160],))), ("loma_describe", (Describe(m), (x[..., :224, :224],))), ("loma_match_3", (Match(net(3)), (pa[:, :300], da[:, :300], pb, db))), ("loma_match_9", (Match(m), (pa[:, :300], da[:, :300], pb, db)))):
        if "match" in f: y = q[0](*q[1]); z = q[0].m(*[q[1][i] for i in (0, 2, 1, 3)])["scores"]; print("  rewritten against the authors' code", float((y - z).abs().max()), "of", float(z.max()))
        s = o.InferenceSession(str(OUT / (f + ".onnx")), providers=["CPUExecutionProvider"]); r = s.run(None, {i.name: v.numpy() for i, v in zip(s.get_inputs(), q[1])}); t = q[0](*q[1]); t = t if isinstance(t, tuple) else (t,)
        print(f, "largest difference", max(float(np.abs(a - b.numpy()).max()) for a, b in zip(r, t)), "of", max(float(b.abs().max()) for b in t), sorted({n.op_type for n in __import__("onnx").load(str(OUT / (f + ".onnx"))).graph.node}))
