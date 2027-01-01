// Runs DASH off the page's thread, so that the page keeps answering while it works.
"use strict";
importScripts("dash.js");
const ready = createDash();

onmessage = async ({data: {a, b, settings}}) => {
  try {
    const dash = await ready;
    const put = p => { const at = dash._malloc(p.gray.length); if (!at) throw new Error("not enough memory for photos this large"); dash.HEAPU8.set(p.gray, at); return at; };
    const pa = put(a), pb = put(b), turned = settings.rotation !== undefined;
    const start = performance.now();
    const status = dash._dash_run(pa, a.width, a.height, pb, b.width, b.height, settings.preset === "embedded" ? 1 : 0, settings.grow ? 1 : 0, settings.saddles ? 1 : 0,
      Number(settings.max_keypoints || 0), turned ? 1 : 0, turned ? Number(settings.rotation) * Math.PI / 180 : 0);
    const ms = performance.now() - start;
    dash._free(pa); dash._free(pb);
    if (status) throw new Error(`DASH refused the photos (status ${status})`);
    let at = dash._dash_result() / 4;
    const take = count => dash.HEAPF32.slice(at, at += count);
    const [n, foundA, foundB, drawnA, drawnB, rotation, support] = take(7);
    const rows = count => { const flat = take(4 * count); return Array.from({length: count}, (_, i) => Array.from(flat.subarray(4 * i, 4 * i + 4))); };
    postMessage({matches: rows(n), found_a: foundA, found_b: foundB, keypoints_a: rows(drawnA), keypoints_b: rows(drawnB), rotation: rotation * 180 / Math.PI, support, given_rotation: turned, ms});
  } catch (e) {
    postMessage({error: String(e && e.message || e)});
  }
};
