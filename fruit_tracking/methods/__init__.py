"""Build any of the 24 trackers by name. Imports are lazy, so a method's dependencies load only when used."""
from __future__ import annotations

from .base import TakeInfo, Tracker


def build(method: str, settings: dict, take: TakeInfo) -> Tracker:
    if method == "sort":
        from .box_motion import Sort
        return Sort(settings, take)
    if method == "ocsort":
        from .box_motion import OcSort
        return OcSort(settings, take)
    if method == "sfsort":
        from .box_motion import SfSort
        return SfSort(settings, take)
    if method in ("bytetrack", "botsort"):
        from .box_motion import Ultralytics
        return Ultralytics(settings, take, method)
    if method in ("boosttrack", "boosttrack_pp"):
        from .box_motion import BoostTrackBoxes
        return BoostTrackBoxes(settings, take, plus_plus=method == "boosttrack_pp")
    if method == "deepsort":
        from .appearance import DeepSort
        return DeepSort(settings, take)
    if method == "strongsort":
        from .appearance import StrongSort
        return StrongSort(settings, take)
    if method in ("boosttrack_reid", "boosttrack_pp_reid"):
        from .appearance import BoostTrackReid
        return BoostTrackReid(settings, take, plus_plus=method == "boosttrack_pp_reid")
    if method == "croptrack":
        from .appearance import CropTrack
        return CropTrack(settings, take)
    if method == "aflink":
        from .global_association import AFLink
        return AFLink(settings, take)
    if method == "ultrack":
        from .global_association import Ultrack
        return Ultrack(settings, take)
    if method == "nestcount":
        from .configuration import NeSTCount
        return NeSTCount(settings, take)
    if method in ("bcpd", "det"):
        from .configuration import Registration
        return Registration(settings, take, method)
    if method in ("xmem", "xmempp"):
        from .video_masks import XMem
        return XMem(settings, take, plus_plus=method == "xmempp")
    if method == "cutie":
        from .video_masks import Cutie
        return Cutie(settings, take)
    if method == "deva":
        from .video_masks import Deva
        return Deva(settings, take)
    if method == "lucas_kanade":
        from .points import LucasKanade
        return LucasKanade(settings, take)
    if method == "cotracker3":
        from .points import CoTracker3
        return CoTracker3(settings, take)
    if method == "tapnextpp":
        from .points import TapNextPP
        return TapNextPP(settings, take)
    raise ValueError(f"Unknown method {method!r}")
