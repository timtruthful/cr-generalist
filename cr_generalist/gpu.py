"""The limits every script that uses the GPU keeps to, as options of its command line."""

from __future__ import annotations

from pathlib import Path

from .pace import Limits, Pace


def add_limits(parser, *, disk: bool = False) -> None:
    """``disk`` for a long run, which could fill it up."""
    usual = Limits()
    parser.add_argument("--target-c", type=float, default=usual.target_c,
                        help="C, the GPU temperature short rests hold; 0: no rests")  # fmt: skip
    parser.add_argument("--hot-c", type=float, default=usual.hot_c,
                        help="C, to idle at if it gets there anyway; 0: no limit")  # fmt: skip
    parser.add_argument("--cool-c", type=float, default=usual.cool_c, help="C, to go on at")
    parser.add_argument("--work-share", type=float, default=usual.work_share,
                        help="the most of the time to work")  # fmt: skip
    if not disk:
        return
    parser.add_argument("--free-gb", type=float, default=usual.free_gb,
                        help="stop when the disk has less free")  # fmt: skip
    parser.add_argument("--also-watch", nargs="*", default=[], metavar="FOLDER",
                        help="more folders whose disks must keep that much free")  # fmt: skip


def pace_of(args, folder: str | Path, device, *, signals: bool = True) -> Pace:
    """The pace these options ask for. Where no GPU is used its temperature is not looked at."""
    watched = str(device).startswith("cuda") and args.hot_c > 0
    limits = Limits(
        hot_c=args.hot_c if watched else None,
        cool_c=args.cool_c,
        target_c=args.target_c or None,
        work_share=args.work_share,
        free_gb=getattr(args, "free_gb", 0.0),
        also_watch=tuple(getattr(args, "also_watch", ())),
    )
    pace = Pace(folder, limits)
    if signals:
        pace.catch_signals()
    return pace
