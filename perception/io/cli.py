"""`perception calib | record | sources` subcommands (registered into the main CLI with add_subparsers(sub)).

    perception sources                                         list connected RGB-D cameras
    perception calib board --out board.png --squares 7x5 --square-mm 30 [--marker-mm 22] [--dpi 300]
    perception calib table --source realsense|orbbec|<folder> --out calib.json --squares 7x5 --square-mm 30
                           --marker-mm 22 [--frames 15] [--origin center|corner] [--no-depth-refine]
    perception record --source realsense --calib calib.json --seconds 20 --out bench/recordings/NAME --object tshirt
                      [--template t.obj | --flat-template] [--every N] [--width 640 --height 480 --fps 30]

Each parser sets `func`; the main CLI calls `args.func(args)` and returns its exit code.
"""
import os


def _src_kw(a):
    kw = {}
    head = a.source.split(":")[0].lower()
    if head in ("realsense", "rs", "orbbec"):
        for k in ("width", "height", "fps"):
            if getattr(a, k, None):
                kw[k] = getattr(a, k)
    return kw


def _add_cam(p):
    p.add_argument("--source", required=True, help="realsense[:serial] | orbbec[:serial] | recording or image folder")
    p.add_argument("--width", type=int, default=None); p.add_argument("--height", type=int, default=None)
    p.add_argument("--fps", type=int, default=None)


def _add_board(p):
    p.add_argument("--squares", default="7x5", help="squares along x and y, e.g. 7x5")
    p.add_argument("--square-mm", type=float, default=30.0, help="square side as PRINTED (measure it)")
    p.add_argument("--marker-mm", type=float, default=None, help="marker side (default 0.73 x square)")
    p.add_argument("--dict", default="DICT_5X5_100", help="ArUco dictionary name")


def add_subparsers(sub):
    s = sub.add_parser("sources", help="list connected RGB-D cameras"); s.set_defaults(func=cli_sources)
    c = sub.add_parser("calib", help="print a ChArUco board / calibrate the camera to the table")
    cs = c.add_subparsers(dest="calib_cmd", required=True)
    b = cs.add_parser("board", help="write a printable ChArUco board PNG")
    b.add_argument("--out", default="board.png"); b.add_argument("--dpi", type=int, default=300); _add_board(b)
    t = cs.add_parser("table", help="camera -> table pose from the board lying on the table")
    _add_cam(t); _add_board(t); t.add_argument("--out", default="calib.json")
    t.add_argument("--frames", type=int, default=15, help="frames to average (depth median)")
    t.add_argument("--origin", choices=["center", "corner"], default="center")
    t.add_argument("--no-depth-refine", action="store_true", help="keep the PnP-only pose (do not snap to the depth plane)")
    c.set_defaults(func=cli_calib)
    r = sub.add_parser("record", help="record a camera into a perception recording folder")
    _add_cam(r); r.add_argument("--calib", default=None, help="calib.json (not needed for recording sources)")
    r.add_argument("--seconds", type=float, default=None); r.add_argument("--frames", type=int, default=None)
    r.add_argument("--out", required=True); r.add_argument("--object", default="tshirt")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--template", default=None, help=".obj in the table frame, placed where the object lies at frame 0")
    g.add_argument("--flat-template", action="store_true", help="build a planar template from the first frame (flat garment)")
    r.add_argument("--every", type=int, default=1, help="keep every N-th frame")
    r.add_argument("--notes", default="")
    r.set_defaults(func=cli_record)
    return sub


def cli_sources(a):
    from .sources import list_cameras
    cams = list_cameras()
    if not cams:
        print("no RGB-D camera found (or no camera SDK installed: pip install pyrealsense2 / pyorbbecsdk2)")
        return 1
    for backend, serial, name in cams:
        print(f"{backend}:{serial}   {name}")
    return 0


def cli_calib(a):
    from . import calib as C
    spec = C.BoardSpec.parse(a.squares, a.square_mm, a.marker_mm, a.dict)
    if a.calib_cmd == "board":
        img = C.generate_board_image(a.out, spec, dpi=a.dpi)
        print(f"wrote {a.out} ({img.shape[1]}x{img.shape[0]} px at {a.dpi} dpi; board {spec.size_m[0] * 1000:.0f} x "
              f"{spec.size_m[1] * 1000:.0f} mm). Print at 100 % / actual size, glue flat on card, MEASURE a square and "
              f"pass that as --square-mm to `perception calib table`.")
        return 0
    from .sources import open_source
    with open_source(a.source, **_src_kw(a)) as src:
        cal = C.calibrate_from_source(src, spec, n=a.frames, origin=a.origin, refine=not a.no_depth_refine)
    C.save_calibration(a.out, cal)
    print(C.summary(cal)); print(f"wrote {a.out}")
    return 0


def cli_record(a):
    from .sources import open_source
    from .record import record
    if a.seconds is None and a.frames is None and a.source.split(":")[0].lower() in ("realsense", "rs", "orbbec"):
        print("give --seconds or --frames for a live camera"); return 1
    if os.path.exists(os.path.join(a.out, "recording.json")):
        print(f"{a.out} already holds a recording; choose another --out"); return 1
    with open_source(a.source, **_src_kw(a)) as src:
        if src.__class__.__name__ in ("RealSenseSource", "OrbbecSource"):
            print("recording... (Ctrl+C stops early and discards)")
        record(src, a.out, seconds=a.seconds, frames=a.frames, object_type=a.object, template_obj=a.template,
               calib=a.calib, flat_template=a.flat_template, every=a.every, notes=a.notes)
    from perception.testbench.recording import check
    P, W = check(a.out)
    for x in P:
        print("  problem:", x)
    for x in W:
        print("  warning:", x)
    return 1 if P else 0
