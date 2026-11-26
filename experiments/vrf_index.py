"""Read the central directory of the split VR-Folding archive (folding_dataset.z01..z268 + .zip)
without downloading all 138 GB, and build an index of which archive part holds each sequence.

Archive layout (verified): ZIP64, 269 parts, central directory starts on disk 264 (file .z265)
at offset 383229242, size ~1.78 GB, 10,282,476 entries. Disk k (0-based) is file .z{k+1:02d},
the last disk (268) is the .zip file.
Saves index.pkl: list of (name, disk, local_header_offset, compressed_size, method) for files
under */samples/* (per-frame data) plus summary per (category, video).
Usage: python -I vrf_index.py <dir_with_parts> <out_index.pkl>
"""
import os, pickle, struct, sys, collections

CD_DISK, CD_OFF, CD_SIZE = 264, 383229242, None


def part_path(d, disk):
    return os.path.join(d, "folding_dataset.zip" if disk == 268 else f"folding_dataset.z{disk + 1:02d}")


def read_cd(d):
    buf = bytearray()
    for disk in range(CD_DISK, 269):
        with open(part_path(d, disk), "rb") as f:
            if disk == CD_DISK: f.seek(CD_OFF)
            buf += f.read()
    return bytes(buf)


def parse(cd):
    p, out = 0, []
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (vm, vn, flag, meth, t, dt, crc, cs, us, nl, el, cl, dsk, ia, ea, off) = struct.unpack("<HHHHHHIIIHHHHHII", cd[p + 4:p + 46])
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        extra = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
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
        out.append((name, dsk, off, cs, meth))
        p += 46 + nl + el + cl
    return out


if __name__ == "__main__":
    d, outp = sys.argv[1], sys.argv[2]
    cd = read_cd(d); print(f"central directory bytes read: {len(cd)/1e6:.0f} MB", flush=True)
    ents = parse(cd); print(f"entries parsed: {len(ents)}", flush=True)
    samples = [e for e in ents if "/samples/" in e[0]]
    # name: vr_folding_dataset.zarr/<Cat>/samples/<inst>_<Cat>_<video>_<frame>/...
    summ = collections.defaultdict(lambda: dict(frames=set(), disks=set(), bytes=0))
    for name, dsk, off, cs, meth in samples:
        parts = name.split("/")
        if len(parts) < 4 or parts[3].count("_") < 3: continue
        cat, grp = parts[1], parts[3]
        inst, _, vid, frm = grp.rsplit("_", 3)
        s = summ[(cat, inst, vid)]; s["frames"].add(frm); s["disks"].add(dsk); s["bytes"] += cs
    cats = collections.Counter(k[0] for k in summ)
    print("videos per category:", dict(cats))
    for c in cats:
        vids = [(k, v) for k, v in summ.items() if k[0] == c]
        nf = [len(v["frames"]) for _, v in vids]; gb = sum(v["bytes"] for _, v in vids) / 1e9
        dmin = min(min(v["disks"]) for _, v in vids); dmax = max(max(v["disks"]) for _, v in vids)
        print(f"  {c:10s} videos {len(vids):4d}  frames/video median {sorted(nf)[len(nf)//2]:4d}  total {gb:6.1f} GB  disks {dmin}-{dmax}")
    pickle.dump(dict(samples=samples, other=[e for e in ents if "/samples/" not in e[0]],
                     summary={k: dict(frames=sorted(v["frames"]), disks=sorted(v["disks"]), bytes=v["bytes"]) for k, v in summ.items()}),
                open(outp, "wb"))
    print("index saved ->", outp)
