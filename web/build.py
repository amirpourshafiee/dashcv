"""Writes web/site/index.html from the page of python/dashcv/view.py, so that the viewer and the demo are one page, and copies the other files beside it."""
import ast
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = ROOT / "web/site"

BACKEND = """// <backend> DASH compiled to WebAssembly, in a worker
const TIMED = "in your browser, one core, pixels to matches";
let worker = null;
function solve(a, b, settings) {
  return new Promise((resolve, reject) => {
    if (!worker) worker = new Worker("worker.js");
    const fail = text => { worker.terminate(); worker = null; reject(new Error(text)); };
    worker.onmessage = ({data}) => data.error ? fail(data.error) : resolve(data);
    worker.onerror = () => fail("the browser could not run DASH (it needs WebAssembly SIMD: Safari 16.4, Chrome 91, Firefox 89 or newer)");
    const side = p => ({gray: p.gray, width: p.picture.width, height: p.picture.height});
    worker.postMessage({a: side(a), b: side(b), settings});
  });
}
async function sample() {
  say("Loading the sample photos...");
  for (const [i, name] of [[0, "left.jpg"], [1, "right.jpg"]]) if (!await load(i, await (await fetch(name)).blob(), name)) return;
  match();
}
$("sample").addEventListener("click", sample);
// </backend>
"""


def page():
    tree = ast.parse((ROOT / "python/dashcv/view.py").read_text(encoding="utf8"))
    return next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "PAGE" if isinstance(n.targets[0], ast.Name))


def demo(html):
    def swap(old, new):
        nonlocal html
        if html.count(old) != 1:
            raise SystemExit(f"the viewer page has changed: expected once: {old!r}")
        html = html.replace(old, new)

    start, end = html.index("// <backend>"), html.index("// </backend>\n") + len("// </backend>\n")
    html = html[:start] + BACKEND + html[end:]
    swap("<title>DASH viewer</title>", "<title>DASH demo: match two photos in your browser</title>")
    swap("<h1>DASH viewer</h1><p>Drop two photos of the same place or thing. Nothing leaves this computer.</p>",
         '<h1>DASH demo</h1><p>Find the same points in two photos. It runs in your browser: your photos are not uploaded. '
         '<a href="https://github.com/amirpourshafiee/dashcv">Code, benchmarks and limits</a></p>'
         '<p>DASH is a classical method for similar light and the same kind of camera. It fails on large changes of light, season or viewpoint, where neural matchers do far better.</p>')
    swap('<button class="main" id="go" disabled>Match</button>', '<button class="main" id="go" disabled>Match</button><button id="sample">Try sample photos</button>')
    swap('<option selected>1600</option>', '<option>1600</option>')
    swap('<option>1200</option>', '<option selected>1200</option>')
    swap("header p{", "a{color:var(--blue)}header p{")
    swap("</div>\n<script>", '</div>\n<footer style="padding:0 20px 20px;color:var(--dim)">Sample photos: <a href="https://polyhaven.com">Poly Haven</a>, CC0. In the browser DASH is a few times slower than the native library. MIT license.</footer>\n<script>')
    return html


if __name__ == "__main__":
    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(demo(page()), encoding="utf8")
    shutil.copy(ROOT / "web/worker.js", SITE)
    for photo in (ROOT / "web/samples").glob("*.jpg"):
        shutil.copy(photo, SITE)
    for notice in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copy(ROOT / notice, SITE / (notice if "." in notice else notice + ".txt"))
