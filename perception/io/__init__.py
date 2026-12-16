"""Camera input, table calibration, recording and first-frame template placement for the Perception SDK.

    sources   Frame, FrameSource backends (RealSense, Orbbec, recording folder, image folder), open_source(spec)
    calib     camera -> table extrinsic (W2C) from a ChArUco board lying on the table; board printing; JSON save/load
    record    record(source, out_path, ...) -> a perception-recording/1 folder
    template  object mask from depth, flat template mesh from a mask, rigid registration of a template to a mask
    cli       `perception calib | record | sources` subcommands

Hardware backends (RealSense, Orbbec) are written against the public SDK APIs but are UNTESTED ON HARDWARE.
See docs/CAMERAS_AND_CALIBRATION.md.
"""
from .sources import Frame, FrameSource, RecordingSource, FolderSource, RealSenseSource, OrbbecSource, open_source, \
    list_cameras, write_folder
from .calib import BoardSpec, calibrate_table, calibrate_from_source, generate_board_image, save_calibration, \
    load_calibration
from .record import record
from .template import object_mask_from_depth, flat_template_from_mask, register_template, render_mask
