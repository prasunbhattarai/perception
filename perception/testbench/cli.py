"""`perception` command line: test cloth-manipulation recordings.

    perception check   <recording>...                     validate recording folders
    perception run     <recording>... [--out DIR]          run, score, report, viewer page per recording
    perception batch   <folder> [--out DIR] [--force]      every recording in a folder (resumable) + summary
    perception compare <run_dir_a> <run_dir_b>             two runs side by side
    perception live    <recording> [--speed X] [--fast] [--drop-late] [--save] [--video F.mp4] [--headless]
                                                           frame-by-frame at camera speed with a live window
    perception convert rgbench   <seq>... | --all  [--out DIR]   (needs this research repository)
    perception convert vrfolding <name>... | --dev N [--out DIR]
    perception doctor                                     check GPU, models, point tracker, optional integrations
    perception calib board|table, record, sources         cameras and calibration (perception/io, docs/CAMERAS_AND_CALIBRATION.md)
    perception export <run_dir> --rerun|--mcap|--npz      export a run (perception/export, docs/EXPORT_AND_ROS2.md)
    perception track --source realsense|<folder> ...      live tracking from a camera (perception/sdk/livecli.py)
Options for run/batch: --preset tshirt|generic, --recorded-tracks, --whole-object, --no-viewer, --open
Defaults: recordings in bench/recordings, results in bench/runs.
"""
import argparse, os, sys, webbrowser


def main(argv=None):
    import perception                                                # noqa: F401 - BLAS thread limit
    from . import recording, runner as R, convert
    ap = argparse.ArgumentParser(prog="perception", description="Test cloth-manipulation recordings with the Perception SDK.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate recording folders"); c.add_argument("paths", nargs="+")
    for name in ("run", "batch"):
        p = sub.add_parser(name, help="run the SDK and write reports" if name == "run" else "run every recording in a folder")
        p.add_argument("paths", nargs="+" if name == "run" else 1)
        p.add_argument("--out", default=os.path.join("bench", "runs"))
        p.add_argument("--preset", default=None); p.add_argument("--recorded-tracks", action="store_true")
        p.add_argument("--whole-object", action="store_true"); p.add_argument("--no-viewer", action="store_true")
        p.add_argument("--open", action="store_true", help="open the viewer / index page when done")
        if name == "batch":
            p.add_argument("--force", action="store_true", help="redo runs that already have a report")
    k = sub.add_parser("compare", help="compare two runs"); k.add_argument("a"); k.add_argument("b")
    lv = sub.add_parser("live", help="play a recording through the engine at camera speed, with a live window")
    lv.add_argument("path"); lv.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    lv.add_argument("--fast", action="store_true", help="as fast as the engine can go (no camera pacing)")
    lv.add_argument("--save", action="store_true", help="also write the run report (bench/runs/<name>)")
    lv.add_argument("--out", default=os.path.join("bench", "runs")); lv.add_argument("--video", default=None)
    lv.add_argument("--headless", action="store_true", help="no window (use with --video)")
    lv.add_argument("--preset", default=None); lv.add_argument("--recorded-tracks", action="store_true")
    lv.add_argument("--whole-object", action="store_true")
    lv.add_argument("--drop-late", action="store_true", help="like a real camera: skip a frame when a newer one has arrived")
    v = sub.add_parser("convert", help="convert a dataset into recordings")
    v.add_argument("source", choices=["rgbench", "vrfolding"]); v.add_argument("names", nargs="*")
    v.add_argument("--all", action="store_true"); v.add_argument("--dev", type=int, default=None)
    v.add_argument("--out", default=os.path.join("bench", "recordings"))
    sub.add_parser("doctor", help="check this machine (GPU, models, point tracker, optional integrations)")
    for mod in ("perception.io.cli", "perception.export.cli", "perception.tasks.cli", "perception.sdk.livecli"):
        try:                                                         # optional command groups
            __import__(mod, fromlist=["add_subparsers"]).add_subparsers(sub)
        except ModuleNotFoundError as e:
            if not e.name or not e.name.startswith(mod.rsplit(".", 1)[0]):
                print(f"note: command group {mod} unavailable ({e})", file=sys.stderr)
        except Exception as e:                                       # noqa: BLE001 - never break the whole CLI
            print(f"note: command group {mod} unavailable ({e.__class__.__name__}: {e})", file=sys.stderr)
    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        from perception.sdk.doctor import main as doctor
        return doctor()
    if getattr(a, "func", None) is not None:
        return a.func(a) or 0

    if a.cmd == "check":
        bad = 0
        for p in a.paths:
            P, W = recording.check(p)
            print(f"{p}: {'OK' if not P else 'PROBLEMS'}")
            for x in P:
                print("  problem:", x)
            for x in W:
                print("  warning:", x)
            bad += bool(P)
        return 1 if bad else 0
    if a.cmd in ("run", "batch"):
        kw = dict(preset=a.preset, recorded_tracks=a.recorded_tracks, whole_object=a.whole_object, viewer=not a.no_viewer)
        if a.cmd == "run":
            last = None
            for p in a.paths:
                P, W = recording.check(p)
                if P:
                    print(f"{p}: not a usable recording: {'; '.join(P)}"); continue
                for x in W:
                    print("  warning:", x)
                last = R.run(p, a.out, **kw)
            R.summary(a.out)
            if a.open and last and not a.no_viewer:
                webbrowser.open("file:///" + os.path.abspath(os.path.join(last, "viewer.html")).replace(os.sep, "/"))
        else:
            s = R.batch(a.paths[0], a.out, force=a.force, **kw)
            print("summary:", s)
            if a.open:
                webbrowser.open("file:///" + os.path.abspath(os.path.join(a.out, "index.html")).replace(os.sep, "/"))
        return 0
    if a.cmd == "live":
        from .live import live
        P, W = recording.check(a.path)
        if P:
            print(f"{a.path}: not a usable recording: {'; '.join(P)}"); return 1
        live(a.path, a.speed, a.fast, a.save, a.out, a.video, a.headless, a.preset, a.recorded_tracks, a.whole_object,
             a.drop_late)
        return 0
    if a.cmd == "compare":
        print(R.compare(a.a, a.b)); return 0
    if a.cmd == "convert":
        if a.source == "rgbench":
            names = convert.rgbench_sequences() if a.all else a.names
            fn = convert.rgbench
        else:
            names = convert.vrfolding_dev(a.dev) if (a.all or a.dev) else a.names
            fn = convert.vrfolding
        if not names:
            print("nothing to convert; available:" if a.source == "rgbench" else "give names or --dev N")
            if a.source == "rgbench":
                print("\n".join("  " + s for s in convert.rgbench_sequences()))
            return 1
        for n in names:
            if recording.is_recording(os.path.join(a.out, n)):
                print(f"skip {n} (exists)"); continue
            print("converted", fn(n, a.out), flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
