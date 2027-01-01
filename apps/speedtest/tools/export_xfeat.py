"""python export_xfeat.py XFEAT_CLONE OUT_FOLDER [480x640]     XFeat and LighterGlue as ONNX files for 640 x 480 photos, or the size given.

What the phone runs is the authors' network, with two changes that ONNX needs: the photo size is fixed, and points come in the order of their scores up to a fixed number.
lighterglue.onnx drops hopeless points on the way as the authors' code does, for the processor. lighterglue_1024.onnx and _2048 keep them all, because
Apple's Core ML wants sizes that are known beforehand. nearest.onnx is XFeat's own quick matcher: mutual nearest neighbours, without a threshold.
check_xfeat.py says how close the result is."""
import sys, pathlib, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1]); from modules.xfeat import XFeat; from modules.lighterglue import LighterGlue
H, W, OUT = (*map(int, sys.argv[3].split("x")[::-1]), pathlib.Path(sys.argv[2])) if len(sys.argv) > 3 else (480, 640, pathlib.Path(sys.argv[2]))
def at(m, p, mode): return F.grid_sample(m, (2 * p / torch.tensor([W - 1., H - 1.]) - 1)[None, :, None], mode=mode, align_corners=False)[0, :, :, 0].T
class Extract(torch.nn.Module):
    def __init__(s, k): super().__init__(); s.x = XFeat(); s.k = k
    def forward(s, image):  # 1 x 1 x 480 x 640, the photo in gray 0..255
        M, K, R = s.x.net(image); M = F.normalize(M, dim=1); heat = s.x.get_kpts_heatmap(K); top = (heat == F.max_pool2d(heat, 5, 1, 2)) & (heat > .05)
        g = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")[::-1], -1).reshape(-1, 2).float()
        # their score is heat times reliability at every maximum; 8192 is more than a photo of this size has
        _, i = torch.topk(torch.where(top, heat, torch.zeros(())).reshape(-1), 8192); p = g[i]; score = torch.where(top.reshape(-1)[i], at(heat, p, "nearest")[:, 0] * at(R, p, "bilinear")[:, 0], torch.zeros(()))
        score, i = torch.topk(score, s.k); p = p[i]
        return p, F.normalize(at(M, p, "bicubic"), dim=-1), score
class Match(torch.nn.Module):
    def __init__(s, prune): super().__init__(); s.net = LighterGlue().net; s.prune = prune
    def forward(s, pa, da, pb, db):
        n = s.net; size = torch.tensor([[float(W), float(H)]]); k = lambda p: (p[None] - size[:, None] / 2) / (size.max() / 2)
        a, b = n.input_proj(da[None]), n.input_proj(db[None]); ea, eb = n.posenc(k(pa)), n.posenc(k(pb)); ia, ib = torch.arange(da.shape[0]), torch.arange(db.shape[0]); last = len(n.transformers) - 1
        for l, t in enumerate(n.transformers):
            a, b = t(a, b, ea, eb)
            if s.prune and l < last:
                keep = lambda d: torch.nonzero(n.log_assignment[l].get_matchability(d)[0] > 1 - .95)[:, 0]
                i, j = keep(a), keep(b); a, ea, ia = a.index_select(1, i), ea.index_select(-2, i), ia.index_select(0, i); b, eb, ib = b.index_select(1, j), eb.index_select(-2, j), ib.index_select(0, j)
        q = n.log_assignment[last](a, b)[0][0, :-1, :-1]; v, j = q.max(1); i = q.max(0).indices
        ok = (i[j] == torch.arange(j.shape[0])) & (v.exp() > .1); r = torch.where(ok, ib[j], -1)
        return torch.full((da.shape[0],), -1).scatter(0, ia, r) if s.prune else r
class Nearest(torch.nn.Module):
    def forward(s, da, db): q = da @ db.T; j = q.max(1).indices; i = q.max(0).indices; return torch.where(i[j] == torch.arange(j.shape[0]), j, -1)
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); torch.set_grad_enabled(False); k = 4096
    torch.onnx.export(Extract(k).eval(), (torch.rand(1, 1, H, W) * 255,), str(OUT / "xfeat.onnx"), input_names=["image"], output_names=["points", "descriptors", "scores"], opset_version=20, dynamo=False)
    p, d = torch.rand(300, 2) * 400, F.normalize(torch.rand(300, 64)); q, e = p[:280] + 1, d[:280]; n, m = torch.export.Dim("n", min=8, max=4096), torch.export.Dim("m", min=8, max=4096)
    go = lambda net, x, f, **shapes: torch.onnx.export(net.eval(), x, str(OUT / f), input_names=list(shapes), output_names=["match"], opset_version=20, dynamo=True, external_data=False, dynamic_shapes={k: {0: v} for k, v in shapes.items()})
    go(Match(True), (p, d, q, e), "lighterglue.onnx", pa=n, da=n, pb=m, db=m)
    for c in (1024, 2048):
        x, y = torch.rand(c, 2) * 400, F.normalize(torch.rand(c, 64)); z = y.clone()  # not y twice: the exporter would merge the two photos into one input
        torch.onnx.export(Match(False).eval(), (x, y, x + 1, z), str(OUT / f"lighterglue_{c}.onnx"), input_names=["pa", "da", "pb", "db"], output_names=["match"], opset_version=20, dynamo=True, external_data=False)
    go(Nearest(), (d, e), "nearest.onnx", da=n, db=m)
