"""`perception export <run_dir> --rerun out.rrd | --mcap out.mcap | --npz out.npz [--recording REC]`

Wire into an argparse parser with add_subparsers(sub); each parsed namespace carries func(args) -> exit code.
Standalone: python -m perception.export.cli <run_dir> --mcap out.mcap
"""
import argparse, os, sys


def _add_args(p):
    p.add_argument("run_dir", help="a saved run folder (bench/runs/<name>, with estimates.npz)")
    p.add_argument("--rerun", metavar="OUT.rrd", help="write a Rerun recording")
    p.add_argument("--mcap", metavar="OUT.mcap", help="write an MCAP file (Foxglove JSON schemas)")
    p.add_argument("--npz", metavar="OUT.npz", help="write fixed-size object-state features (LeRobot-style)")
    p.add_argument("--recording", default=None,
                   help="the run's recording (default: report.json info.recording, or bench/recordings/<name>)")
    p.add_argument("--no-images", action="store_true", help="leave camera images out (smaller files)")
    p.add_argument("--depth", action="store_true", help="also log depth images (Rerun only)")


def run(a):
    if not os.path.exists(os.path.join(a.run_dir, "estimates.npz")):
        print(f"{a.run_dir}: no estimates.npz (not a saved run)"); return 2
    if not (a.rerun or a.mcap or a.npz):
        print("nothing to do: give --rerun, --mcap and/or --npz"); return 2
    if a.rerun:
        from .rerun_log import export_run_rrd
        export_run_rrd(a.run_dir, a.recording, a.rerun, images=not a.no_images, depth=a.depth)
    if a.mcap:
        from .mcap_export import export_run_mcap
        export_run_mcap(a.run_dir, a.mcap, a.recording, images=not a.no_images)
    if a.npz:
        from .lerobot import export_npz_features
        d = export_npz_features(a.run_dir, a.npz)
        print(f"npz: {len(d['frame_index'])} frames -> {a.npz}")
    return 0


def add_subparsers(sub):
    p = sub.add_parser("export", help="export a saved run to Rerun (.rrd), MCAP (Foxglove) or npz features")
    _add_args(p)
    p.set_defaults(func=run)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="perception export")
    _add_args(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
