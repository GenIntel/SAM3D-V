"""
The figures the viewers draw: renders from a few viewpoints in a grid, renders with a growing curve
beside them, curves over the frames of a sequence stacked one above the other, and a timeline of
the sequence like a video player's bar.

A figure drawn for a frame carries no title, the frame's head title says what it is. A curve figure
saved on its own takes one.

    from lib.plots import Curve, Lane, draw_comparison, draw_curves, draw_timeline
    from lib.plots import draw_view_curves, draw_views
    figure = draw_views([("current frame", images, ""), ("change", changed, "grey kept")])
    beside = [("voxels", images, Curve("cells", counts, ["sculpt"], ["#7f9cb8"]))]
    figure = draw_view_curves(beside, here=12)
    rows = [Curve("IoU", iou[:, None], ["previous frame"], ["#1f77b4"], limits=(0.0, 1.0))]
    rows = [Curve("IoU", iou[:, None], ["ours"], ["#3a7d44"], marks=[(flipped, "#3a7d44")])]
    figure = draw_curves(rows, here=12)
    figure = draw_curves(rows, width=7.0, title="SAM3D Voxel Grid   506_72977_141839")
    figure = draw_comparison([Curve("F@2", f2, ["SAM3D", "ours"], colors, note="higher is better")])
    lanes = [Lane("windows", [(0, 10), (10, 30)], ["#9ecae1", "#4292c6"], marks=[0, 20])]
    figure = draw_timeline(202, here=12, lanes=lanes)
"""

from dataclasses import dataclass

import numpy as np

# figure width, inches, and resolution
WIDTH, DPI = 4.5, 150

# the frame on screen
HERE = "#d62728"

# figure width over the height of one row of views
VIEW_ASPECT = 2.6

# height of one row of curves, inches
CURVE_ROW = 1.5

# timeline width and height of one lane, inches
TIMELINE_WIDTH, LANE = 12.0, 0.18

# played and unplayed part of the timeline, and its marked frames
PLAYED, UNPLAYED, MARK = "#525252", "#d9d9d9", "black"

# width and opacity of a marked frame on a curve
MARK_WIDTH, MARK_ALPHA = 0.6, 0.5

# comparison figure: width, height of one row, inches; line width and marker size, points
COMPARISON_WIDTH, COMPARISON_ROW = 9.0, 2.0
COMPARISON_LINE, COMPARISON_MARKER = 1.8, 3.5
# headroom above a bounded axis, share of its range, so a line at the top stays visible
HEADROOM = 0.06
# gridline and note colour
GRID, MUTED = "#d9d9d9", "#52514e"


@dataclass
class Curve:
    """One row of curves: its axis label, one column per line, and a name and colour per line,
    and frames marked by a thin line, as ``(frames, colour)`` pairs."""

    label: str
    values: np.ndarray
    legend: list
    colors: list
    limits: tuple | None = None
    log: bool = False
    stacked: bool = False
    marks: tuple = ()
    note: str = ""


@dataclass
class Lane:
    """One lane of a timeline: its label, spans of frames, first and last, colours cycled, and
    frames marked with a dot."""

    label: str
    spans: list
    colors: list
    marks: list = ()


# a grid of axes at the shared resolution
def _figure(rows, columns, width, height, **options):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(rows, columns, figsize=(width, height), dpi=DPI, squeeze=False, **options)


# renders in a grid, one row per entry, the viewpoints titled over the top row and over any row
# showing other viewpoints than the row above
def draw_views(rows, width=WIDTH):
    """``rows`` are ``(label, {view: image}, footer)``, the footer written under the middle."""
    columns = max(len(images) for _, images, _ in rows)
    figure, axes = _figure(len(rows), columns, width, len(rows) * width / VIEW_ASPECT)
    for index, (label, images, footer) in enumerate(rows):
        titled = index == 0 or list(images) != list(rows[index - 1][1])
        for ax, (view, image) in zip(axes[index], images.items()):
            ax.imshow(image)
            if titled:
                ax.set_title(view, fontsize=6)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[index][0].set_ylabel(label, fontsize=6)
        if footer:
            axes[index][columns // 2].set_xlabel(footer, fontsize=5)
    figure.tight_layout()
    return figure


# renders beside growing curves
def draw_view_curves(rows, here, width=WIDTH):
    """``rows`` are ``(label, {view: image}, Curve)``, the label drawn beside the row by ``cut``."""
    columns = max(len(images) for _, images, _ in rows) + 1
    figure, axes = _figure(len(rows), columns, width, len(rows) * width / columns)
    for index, (_, images, curve) in enumerate(rows):
        for ax, (view, image) in zip(axes[index], images.items()):
            ax.imshow(image)
            if index == 0:
                ax.set_title(view, fontsize=6)
            ax.set_xticks([])
            ax.set_yticks([])
        ax = axes[index][-1]
        values = np.asarray(curve.values).reshape(len(curve.values), -1)
        shown = values[: here + 1].T
        if curve.stacked:
            ax.stackplot(range(len(shown[0])), *shown, labels=curve.legend, colors=curve.colors)
        else:
            for column, name, color in zip(shown, curve.legend, curve.colors):
                ax.plot(column, lw=1.0, label=name, color=color)
        ax.axvline(here, color=HERE, lw=1.0)
        ax.set_xlim(0, len(values) - 1)
        ax.set_ylim(0, values.sum(axis=1).max() if curve.stacked else values.max())
        ax.set_ylabel(curve.label, fontsize=6)
        ax.set_xlabel("frame", fontsize=6)
        ax.tick_params(labelsize=5)
        ax.legend(fontsize=4, loc="upper left", frameon=False)
    figure.tight_layout()
    return figure


# curves over the frames, one row per quantity, the frame on screen marked
def draw_curves(rows, here=None, width=WIDTH, title=""):
    """``rows`` are ``Curve``, sharing the frame axis."""
    figure, axes = _figure(len(rows), 1, width, CURVE_ROW * len(rows), sharex=True)
    for ax, row in zip(axes[:, 0], rows):
        values = np.asarray(row.values).reshape(len(row.values), -1)
        for column, name, color in zip(values.T, row.legend, row.colors):
            ax.plot(column, lw=1.0, label=name, color=color)
        for frames, color in row.marks:
            for frame in frames:
                ax.axvline(frame, color=color, lw=MARK_WIDTH, alpha=MARK_ALPHA)
        if here is not None:
            ax.axvline(here, color=HERE, lw=1.0)
        if row.limits is not None:
            ax.set_ylim(*row.limits)
        if row.log:
            ax.set_yscale("log")
        ax.set_ylabel(row.label, fontsize=6)
        ax.tick_params(labelsize=5)
        ax.legend(fontsize=4, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    # integer ticks on the frame axis
    axes[-1, 0].xaxis.get_major_locator().set_params(integer=True)
    axes[-1, 0].set_xlabel("frame", fontsize=6)
    if title:
        figure.suptitle(title, fontsize=7)
    figure.tight_layout()
    return figure


# methods compared over the frames, one row per quantity, each line's mean in the legend
def draw_comparison(rows, width=COMPARISON_WIDTH, title=""):
    """``rows`` are ``Curve``, one column per method, the note above the row says how to read it."""
    figure, axes = _figure(len(rows), 1, width, COMPARISON_ROW * len(rows), sharex=True)
    for ax, row in zip(axes[:, 0], rows):
        values = np.asarray(row.values, np.float64).reshape(len(row.values), -1)
        for column, name, color in zip(values.T, row.legend, row.colors):
            label = f"{name}, mean {np.nanmean(column):.3g}"
            ax.plot(
                column,
                color=color,
                lw=COMPARISON_LINE,
                marker="o",
                ms=COMPARISON_MARKER,
                mec="white",
                mew=0.5,
                label=label,
            )
        for frames, color in row.marks:
            for frame in frames:
                ax.axvline(frame, color=color, lw=MARK_WIDTH, alpha=MARK_ALPHA, ls=":")
        if row.limits is not None:
            low, high = row.limits
            ax.set_ylim(low, high + HEADROOM * (high - low))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(row.label, fontsize=7)
        ax.set_title(row.note, fontsize=6.5, loc="left", color=MUTED)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    axes[-1, 0].xaxis.get_major_locator().set_params(integer=True)
    axes[-1, 0].set_xlabel("frame", fontsize=7)
    if title:
        figure.suptitle(title, fontsize=8)
    figure.tight_layout()
    return figure


# the sequence as a bar, played up to the frame on screen, one lane per entry below it
def draw_timeline(count, here, lanes=(), width=TIMELINE_WIDTH):
    """``lanes`` are ``Lane``, each span drawn from its first to its last frame."""
    figure, axes = _figure(1, 1, width, LANE * (len(lanes) + 2))
    ax = axes[0, 0]
    names = ["played", *(lane.label for lane in lanes)]
    ax.barh(0, here + 1, left=-0.5, height=0.8, color=PLAYED)
    ax.barh(0, count - here - 1, left=here + 0.5, height=0.8, color=UNPLAYED)
    for row, lane in enumerate(lanes, start=1):
        for index, (first, last) in enumerate(lane.spans):
            color = lane.colors[index % len(lane.colors)]
            ax.barh(row, last - first + 1, left=first - 0.5, height=0.6, color=color)
        ax.scatter(lane.marks, [row] * len(lane.marks), s=6, color=MARK, zorder=3)
    ax.axvline(here, color=HERE, lw=1.5)
    ax.set_xlim(-0.5, count - 0.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.tick_params(axis="x", labelsize=5)
    ax.xaxis.get_major_locator().set_params(integer=True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    figure.tight_layout()
    return figure
