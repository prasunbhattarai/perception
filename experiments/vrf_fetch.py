"""Fetch a SUBSET of VR-Folding (folding task) by HTTP byte ranges, without the 138 GB archive.

Uses index.pkl from vrf_index.py (byte offset of every file inside the 269-part split zip).
Per frame only the small arrays are fetched: mesh/cloth_verts (full garment mesh, incl. hidden
parts), grip_vertex_id (left/right gripped vertex = action), .zattrs; mesh faces once per
video. Point clouds are skipped (we render visibility ourselves).
Output: one npz per video: verts (T,V,3) float32, faces (F,3), grip (T,2) int32 (-1 = none?),
frame_ids (T,), scale.
Data: Xue et al., "GarmentTracking", CVPR 2023, huggingface.co/datasets/robotflow/vr-folding (MIT).
Usage: python -I vrf_fetch.py <index.pkl> <out_dir> <category> <n_videos> [seed]
"""
import glob, json, os, pickle, struct, sys, time, zlib, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import numcodecs

TASK = os.environ.get("VRF_TASK", "folding")           # "flattening": the crumpled-garment task (index: vrf_flat_index.py)
URL = f"https://huggingface.co/datasets/robotflow/vr-folding/resolve/main/data/{TASK}/"
LAST_DISK = {"folding": 268, "flattening": 706}[TASK]
BLOSC = numcodecs.Blosc()


def part_name(disk):
    return f"{TASK}_dataset.zip" if disk == LAST_DISK else f"{TASK}_dataset.z{disk + 1:02d}"


def get_range(disk, lo, hi, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(URL + part_name(disk), headers={"Range": f"bytes={lo}-{hi}"})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"range fetch failed: disk {disk} {lo}-{hi}")


def extract(blob, lo, ent):
    """ent: (name, disk, off, cs, meth) -> raw bytes of that file."""
    name, _, off, cs, meth = ent
    p = off - lo
    assert blob[p:p + 4] == b"PK\x03\x04", name
    nl, el = struct.unpack("<HH", blob[p + 26:p + 30])
    data = blob[p + 30 + nl + el:p + 30 + nl + el + cs]
    return zlib.decompress(data, -15) if meth == 8 else data


def decode_array(zarray_bytes, chunk_bytes):
    meta = json.loads(zarray_bytes)
    raw = BLOSC.decode(chunk_bytes) if meta.get("compressor") else chunk_bytes
    return np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])


def fetch_frame(ents, want_faces):
    """ents: entries of one frame group (same disk assumed). Returns dict of arrays."""
    keys = ["mesh/cloth_verts/", "grip_vertex_id/left_grip_vertex_id/", "grip_vertex_id/right_grip_vertex_id/"]
    if want_faces: keys.append("mesh/cloth_faces_tri/")
    need = [e for e in ents if any(k in e[0] for k in keys) and e[3] > 0] + [e for e in ents if e[0].endswith("/.zattrs")]
    need.sort(key=lambda e: (e[1], e[2]))
    # cluster contiguous entries per disk (gap < 64 KB) to minimise requests
    clusters, cur = [], [need[0]]
    for e in need[1:]:
        if e[1] == cur[-1][1] and e[2] - (cur[-1][2] + cur[-1][3]) < 65536: cur.append(e)
        else: clusters.append(cur); cur = [e]
    clusters.append(cur)
    files = {}
    for cl in clusters:
        disk = cl[0][1]; lo = cl[0][2]; hi = cl[-1][2] + cl[-1][3] + 1024
        blob = get_range(disk, lo, hi)
        if len(blob) < hi - lo + 1:
            # range ran past the end of this archive part: the last file continues at the start
            # of the next part (split-zip spanning; continuation parts carry no extra header)
            blob += get_range(disk + 1, 0, (hi - lo + 1) - len(blob))
        for e in cl: files[e[0]] = extract(blob, lo, e)
    out = {}
    for k in keys:
        za = [v for n, v in files.items() if k in n and n.endswith(".zarray")][0]
        ch = [v for n, v in files.items() if k in n and not n.endswith(".zarray")][0]
        out[k] = decode_array(za, ch)
    attrs = [v for n, v in files.items() if n.endswith("/.zattrs")]
    out["attrs"] = json.loads(attrs[0]) if attrs else {}
    return out


if __name__ == "__main__":
    idx_path, out_dir, cat, n_vid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    D = pickle.load(open(idx_path, "rb"))
    summ = {k: v for k, v in D["summary"].items() if k[0] == cat and len(v["frames"]) >= 30}
    rng = np.random.default_rng(seed)
    keys = sorted(summ); chosen = [keys[i] for i in rng.choice(len(keys), min(n_vid, len(keys)), replace=False)]
    chosen_set = set(chosen)
    groups = collections.defaultdict(list)                       # (cat,inst,vid) -> frame -> entries
    for e in D["samples"]:
        parts = e[0].split("/")
        if len(parts) < 5 or parts[1] != cat or parts[3].count("_") < 3: continue
        inst, _, vid, frm = parts[3].rsplit("_", 3)
        if (cat, inst, vid) in chosen_set: groups[(cat, inst, vid, frm)].append(e)
    del D
    print(f"{cat}: {len(chosen)} videos, {len(groups)} frames selected ({time.time()-t0:.0f}s)", flush=True)
    done = 0
    for vk in chosen:
        fn = os.path.join(out_dir, f"{vk[0]}_{vk[1]}_{vk[2]}.npz")
        sib = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "*", os.path.basename(fn))
        if os.path.exists(fn) or glob.glob(sib): done += 1; continue     # already fetched here or in a sibling folder
        frames = sorted(f for (c, i, v, f) in groups if (c, i, v) == vk)
        try:
            with ThreadPoolExecutor(16) as ex:
                res = list(ex.map(lambda f: fetch_frame(groups[vk + (f,)], f == frames[0]), frames))
        except Exception as err:                      # skip a broken video rather than abort the batch
            print(f"  SKIP {os.path.basename(fn)}: {type(err).__name__}: {err}", flush=True)
            continue
        verts = np.stack([r["mesh/cloth_verts/"] for r in res]).astype(np.float32)
        grip = np.stack([[int(r["grip_vertex_id/left_grip_vertex_id/"][0]), int(r["grip_vertex_id/right_grip_vertex_id/"][0])] for r in res])
        np.savez_compressed(fn, verts=verts, faces=res[0]["mesh/cloth_faces_tri/"].astype(np.int32), grip=grip.astype(np.int32),
                            frame_ids=np.array([int(f) for f in frames]), scale=float(res[0]["attrs"].get("scale", 1.0)))
        done += 1
        print(f"  [{done}/{len(chosen)}] {os.path.basename(fn)}  T={len(frames)} V={verts.shape[1]}  ({time.time()-t0:.0f}s)", flush=True)
    print("done", flush=True)
