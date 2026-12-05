"""
Animated maps of the speed ratio (speed / free-flow) over the Lyon road network.

One function, two uses:
  * rush-hour animation   -> ``animate_ratio(..., h0=16.5, h1=19)``  (to look at how congestion builds and spreads)
  * full-day animation    -> ``animate_ratio(..., h0=0, h1=24)``     (context: the whole day)

``dates`` can be one day (a real day: sparse, flickering because only a fraction of links is observed in
any 15-min bin) or several days of the same type (a "typical" day: the median ratio over the days is shown,
which fills in the map and reveals the recurrent pattern).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection


def _segments(sig, link_ids=None):
    """List of (n,2) coordinate arrays and the link_id of each, for the given links (all if None)."""
    g = sig if link_ids is None else sig[sig.link_id.isin(link_ids)]
    g = g[["link_id", "geometry"]].explode(index_parts=False)
    segs, ids = [], []
    for lid, geom in zip(g.link_id, g.geometry):
        if geom is None or geom.is_empty:
            continue
        segs.append(np.asarray(geom.coords)[:, :2])
        ids.append(lid)
    return segs, np.asarray(ids)


def frame_table(panel: pd.DataFrame, dates, h0: float, h1: float, min_dates: int = 1) -> pd.DataFrame:
    """Median ratio per (time of day, link) over ``dates``, for bins starting in [h0, h1)."""
    d = panel[panel.date.isin(list(dates)) & (panel.hour >= h0) & (panel.hour < h1)].copy()
    d["tod"] = d.bin.dt.hour * 60 + d.bin.dt.minute
    g = d.groupby(["tod", "link_id"]).ratio.agg(med="median", n="size").reset_index()
    return g[g.n >= min_dates]


def animate_ratio(panel: pd.DataFrame, sig, dates, h0: float, h1: float, out_path: str, fps: int = 3,
                  vmin: float = 0.3, vmax: float = 1.0, title: str = "", min_dates: int = 1,
                  line_width: float = 1.3, dpi: int = 70, size: float = 7.0) -> str:
    """Write a GIF of the link-level speed ratio, one frame per 15-min bin, and return its path.

    ``panel`` must contain: date, bin, hour, link_id, ratio  (see congestion.add_ratio)."""
    frames = frame_table(panel, dates, h0, h1, min_dates)
    if frames.empty:
        raise ValueError("no observation for these dates / hours")
    tods = sorted(frames.tod.unique())
    by_t = {t: s.set_index("link_id").med for t, s in frames.groupby("tod")}

    segs, ids = _segments(sig, frames.link_id.unique())
    bg_segs, _ = _segments(sig)
    allx = np.concatenate([s[:, 0] for s in segs]); ally = np.concatenate([s[:, 1] for s in segs])
    pad = 0.01

    fig, ax = plt.subplots(figsize=(size, size))
    ax.add_collection(LineCollection(bg_segs, colors="#d9d9d9", linewidths=0.25))
    lc = LineCollection(segs, linewidths=line_width)
    ax.add_collection(lc)
    ax.set_xlim(allx.min() - pad, allx.max() + pad); ax.set_ylim(ally.min() - pad, ally.max() + pad)
    ax.set_aspect(1 / np.cos(np.radians(45.75))); ax.set_axis_off()
    cmap, norm = plt.get_cmap("RdYlGn"), plt.Normalize(vmin, vmax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.55, label="speed / free-flow  (red = slow)")
    ttl = ax.set_title("")
    n_dates = len(list(dates))

    def update(k):
        t = tods[k]
        vals = pd.Series(ids).map(by_t[t]).to_numpy(dtype=float)
        rgba = cmap(norm(np.nan_to_num(vals, nan=1.0)))
        rgba[np.isnan(vals), 3] = 0.0                      # unobserved links: invisible
        lc.set_color(rgba)
        ttl.set_text(f"{title}  {t // 60:02d}:{t % 60:02d}   ({int(np.isfinite(vals).sum())} links observed, {n_dates} day(s))")
        return lc, ttl

    anim = FuncAnimation(fig, update, frames=len(tods), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out_path
