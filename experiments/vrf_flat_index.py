"""Index the VR-Folding FLATTENING archive (363 GB, 707 parts) without downloading it.

Real counterpart for the user's crumpled-then-lifted idea: in the flattening task a crumpled garment is picked up
(often fully off the table) and flattened. Same split-zip ZIP64 layout as folding (see vrf_index.py). Its central
directory is 5.15 GB / 29.3M entries. It is streamed by HTTP range requests and parsed on the fly. Only the entries
vrf_fetch.py needs are kept (mesh verts, faces, grip ids, .zattrs) for one category, so RAM stays small.

Resumable: CD chunks are cached in data_dl/vrflattening/cd/ (one file per 64 MB chunk).
Output: data_dl/vrflattening/index.pkl in the same format as vrf_index.py (samples, other=[], summary).
Usage: python -I vrf_flat_index.py [category=Tshirt]
"""
import collections, os, pickle, struct, sys, time, urllib.request

URL = "https://huggingface.co/datasets/robotflow/vr-folding/resolve/main/data/flattening/"
PART, LAST_DISK, LAST_SIZE = 513802240, 706, 135278216
CD_DISK, CD_OFF, CD_SIZE, N_ENT = 696, 122915327, None, 29328058
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_dl", "vrflattening")
CHUNK = 64 << 20
KEEP = ("mesh/cloth_verts/", "mesh/cloth_faces_tri/", "grip_vertex_id/left_grip_vertex_id/",
        "grip_vertex_id/right_grip_vertex_id/")


_SIZES = None


def part_size(disk):
    """Real byte size of each part (they differ by a few bytes near the end), from the HuggingFace listing."""
    global _SIZES
    if _SIZES is None:
        import json
        lst = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/robotflow/vr-folding/tree/main/data/flattening", timeout=60))
        _SIZES = {x["path"].split("/")[-1]: x["size"] for x in lst}
    return _SIZES[part_name(disk)]


def part_name(disk):
    return "flattening_dataset.zip" if disk == LAST_DISK else f"flattening_dataset.z{disk + 1:02d}"


def get(disk, lo, hi, tries=6):
    """Bytes lo..hi of one part; a short read (connection dropped mid-body) fetches the remainder."""
    out, k = b"", 0
    while lo + len(out) <= hi:
        try:
            r = urllib.request.Request(URL + part_name(disk), headers={"Range": f"bytes={lo + len(out)}-{hi}"})
            out += urllib.request.urlopen(r, timeout=120).read()
        except Exception:
            k += 1
            if k > tries:
                raise RuntimeError(f"range fetch failed: disk {disk} {lo}-{hi}")
            time.sleep(2 + 4 * k)
    return out


def cd_size():
    tail = get(LAST_DISK, LAST_SIZE - 65536, LAST_SIZE - 1); q = tail.rfind(b"PK\x06\x06")
    return struct.unpack("<IQHHIIQQQQ", tail[q:q + 56])[8]


def chunks(total):
    """Yield the central directory as consecutive byte chunks (cached on disk), crossing part boundaries."""
    os.makedirs(os.path.join(OUT, "cd"), exist_ok=True)
    disk, off, got, i = CD_DISK, CD_OFF, 0, 0
    while got < total:
        fn = os.path.join(OUT, "cd", f"{i:04d}.bin")
        psize = part_size(disk)
        n = min(CHUNK, total - got, psize - off)
        if os.path.exists(fn) and os.path.getsize(fn) == n:
            b = open(fn, "rb").read()
        else:
            b = get(disk, off, off + n - 1); assert len(b) == n, (len(b), n)
            open(fn + ".tmp", "wb").write(b); os.replace(fn + ".tmp", fn)
        yield b
        got += n; off += n; i += 1
        if off >= psize:
            disk, off = disk + 1, 0


def main(cat="Tshirt"):
    t0 = time.time(); total = cd_size(); print(f"central directory {total / 1e9:.2f} GB", flush=True)
    buf, seen, keep, cats, done = b"", 0, [], collections.Counter(), 0
    for b in chunks(total):
        buf += b; p = 0; done += len(b)
        while p + 46 <= len(buf):
            assert buf[p:p + 4] == b"PK\x01\x02", "lost sync"
            (vm, vn, flag, meth, t, dt, crc, cs, us, nl, el, cl, dsk, ia, ea, off) = struct.unpack("<HHHHHHIIIHHHHHII", buf[p + 4:p + 46])
            end = p + 46 + nl + el + cl
            if end > len(buf):
                break
            name = buf[p + 46:p + 46 + nl].decode("utf-8", "replace"); seen += 1
            parts = name.split("/")
            if len(parts) > 1:
                cats[parts[1]] += 0 if len(parts) > 3 else 1
            if len(parts) > 4 and parts[1] == cat and parts[2] == "samples" and (name.endswith("/.zattrs") or any(k in name for k in KEEP)):
                extra = buf[p + 46 + nl:p + 46 + nl + el]; q = 0
                while q + 4 <= len(extra):
                    hid, hs = struct.unpack("<HH", extra[q:q + 4])
                    if hid == 1:
                        vals = extra[q + 4:q + 4 + hs]; r = 0
                        if us == 0xFFFFFFFF: us = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                        if cs == 0xFFFFFFFF: cs = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                        if off == 0xFFFFFFFF: off = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                        if dsk == 0xFFFF: dsk = struct.unpack("<I", vals[r:r + 4])[0]; r += 4
                        break
                    q += 4 + hs
                keep.append((name, dsk, off, cs, meth))
            p = end
        buf = buf[p:]
        print(f"  {done / 1e9:.2f}/{total / 1e9:.2f} GB, {seen:,} entries, kept {len(keep):,} ({time.time() - t0:.0f}s)", flush=True)
    print("top-level entries per category:", dict(cats), flush=True)
    summ = collections.defaultdict(lambda: dict(frames=set(), disks=set(), bytes=0))
    for name, dsk, off, cs, meth in keep:
        grp = name.split("/")[3]
        if grp.count("_") < 3:
            continue
        inst, _, vid, frm = grp.rsplit("_", 3)
        s = summ[(cat, inst, vid)]; s["frames"].add(frm); s["disks"].add(dsk); s["bytes"] += cs
    nf = sorted(len(v["frames"]) for v in summ.values())
    print(f"{cat}: {len(summ)} videos, frames/video median {nf[len(nf) // 2] if nf else 0}, "
          f"{sum(v['bytes'] for v in summ.values()) / 1e9:.2f} GB to fetch for all", flush=True)
    out = os.path.join(OUT, "index.pkl")
    pickle.dump(dict(samples=keep, other=[], summary={k: dict(frames=sorted(v["frames"]), disks=sorted(v["disks"]), bytes=v["bytes"])
                                                      for k, v in summ.items()}), open(out + ".tmp", "wb"))
    os.replace(out + ".tmp", out); print("index saved ->", out, flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["Tshirt"]))
