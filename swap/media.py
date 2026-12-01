"""Video facts as they are displayed. Phone videos store the sensor's landscape size plus a rotation tag; reading
the raw width/height turned a portrait iPhone clip into a 1280x704 landscape crop (run 13, 2026-12-01)."""
from __future__ import annotations

import json, subprocess


def parse_size(probe: dict) -> tuple[int, int]:
    s = probe['streams'][0]
    w, h = int(s['width']), int(s['height'])
    rot = 0
    for side in s.get('side_data_list') or []:
        if 'rotation' in side:
            rot = int(float(side['rotation']))
    if not rot and (s.get('tags') or {}).get('rotate'):
        rot = int(float(s['tags']['rotate']))
    return (h, w) if abs(rot) % 180 == 90 else (w, h)


def display_size(path: str) -> tuple[int, int]:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height:stream_side_data=rotation:stream_tags=rotate', '-of', 'json', path],
                         capture_output=True, text=True).stdout
    return parse_size(json.loads(out))
