import csv
import os
from statistics import median, quantiles

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sim.caves import CAVE_NAMES


# draws the figures and tables from the csv files made by experiments.py
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# each method keeps the same color in every figure
STYLES = {
    "slam": ("#257de0", "SLAM"),
    "odometry": ("#f47230", "Odometry alone"),
    "legs": ("#257de0", "Moving legs"),
    "fixed_width": ("#f47230", "Fixed width")
}

GRAY = "#6b6b68"


def readRows(part):

    path = os.path.join(RESULTS, f"runs_{part}.csv")

    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


# all values of one column for one test
def getValues(rows, column, test, cave=None):

    return [
        float(row[column]) for row in rows
        if row["test"] == test and cave in (None, row["cave"])
    ]


# median with the middle half of the runs
# errors are not evenly spread, so a mean with a deviation would mislead
def getMiddle(values):

    low, _, high = quantiles(values, n=4)

    return median(values), low, high


def save(figure, name):

    folder = os.path.join(RESULTS, "figures")
    os.makedirs(folder, exist_ok=True)

    figure.savefig(
        os.path.join(folder, name),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(figure)


def cleanAxis(axis, gridAxis):

    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=gridAxis, color="#e5e5e2", linewidth=0.7)
    axis.set_axisbelow(True)


# dots for the median and lines for the middle half, one row for each label
def drawDots(axis, labels, groups):

    for number, (color, label, values) in enumerate(groups):

        shift = (number - (len(groups) - 1) / 2) * 0.26

        for place, group in enumerate(values):

            middle, low, high = getMiddle(group)
            y = place + shift

            axis.plot([low, high], [y, y], color=color, linewidth=2)
            axis.plot(
                middle, y, "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                label=label if place == 0 else None
            )

    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    cleanAxis(axis, "x")


# position error in every cave, with lidar and with the camera
def drawLocalization():

    figure, axes = plt.subplots(
        1, 2,
        figsize=(10, 3.6),
        gridspec_kw={"width_ratios": [7, 4]},
        layout="constrained"
    )

    cameraRows = readRows("camera")
    cameraCaves = ["long_tube", "branches", "hazards", "loop"]

    for axis, title, rows, caves in [
        (axes[0], "3D LiDAR", readRows("localization"), CAVE_NAMES),
        (axes[1], "Stereo camera", cameraRows, cameraCaves)
    ]:

        drawDots(axis, caves, [
            (*STYLES[mode], [
                getValues(rows, "error_mean", mode, cave) for cave in caves
            ])
            for mode in ["slam", "odometry"]
        ])

        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Mean 3D position error (m)")
        axis.set_xlim(left=0)

    axes[0].legend(frameon=False, loc="best")
    save(figure, "localization.png")


# share of runs that got through each passage
def drawLegs():

    rows = readRows("legs")
    caves = sorted({row["cave"] for row in rows})
    widths = [float(cave.split("_")[1]) for cave in caves]

    figure, axis = plt.subplots(figsize=(6, 3.4), layout="constrained")

    for mode, marker in [("legs", "o"), ("fixed_width", "s")]:

        color, label = STYLES[mode]
        shares = []

        for cave in caves:

            farthest = getValues(rows, "farthest", mode, cave)
            shares.append(
                100 * sum(y > 19 for y in farthest) / len(farthest)
            )

        axis.plot(
            widths, shares,
            color=color,
            marker=marker,
            markersize=8,
            markeredgecolor="white",
            linewidth=2,
            label=label
        )

    axis.set_xticks(widths)
    axis.set_ylim(-4, 104)
    axis.set_xlabel("Passage width at the floor (m)")
    axis.set_ylabel("Runs that got through (%)")
    axis.legend(frameon=False)
    cleanAxis(axis, "y")
    save(figure, "legs.png")


# changing one part of the lidar at a time
def drawSensor():

    rows = readRows("localization") + readRows("sensor")
    tests = [
        ("slam", "16 beams, 360°, 25 m"),
        ("beams_32", "32 beams"),
        ("beams_8", "8 beams"),
        ("range_10", "10 m range"),
        ("noise_10cm", "10 cm range noise"),
        ("view_180", "180° view"),
        ("view_80", "80° view")
    ]

    figure, axes = plt.subplots(
        1, 2,
        figsize=(10, 3.6),
        sharey=True,
        layout="constrained"
    )

    for axis, column, label, factor in [
        (axes[0], "error_mean", "Mean 3D position error (m)", 1),
        (axes[1], "mapped", "Reachable ground mapped (%)", 100)
    ]:

        groups = [
            [
                value * factor for cave in ["long_tube", "branches"]
                for value in getValues(rows, column, test, cave)
            ]
            for test, _ in tests
        ]

        drawDots(axis, [name for _, name in tests], [
            ("#257de0", None, groups)
        ])
        axis.set_xlabel(label)

        # a little space after 100, so the dots are not cut off
        axis.set_xlim(0, 104 if factor == 100 else None)

    # inverted twice because both panels share this axis
    axes[0].set_ylim(len(tests) - 0.5, -0.5)
    save(figure, "sensor.png")


# how much light the camera needs
def drawHeadlights():

    rows = readRows("camera")
    tests = [
        ("slam", "full"), ("headlights_0.3", "30%"),
        ("headlights_0.1", "10%"), ("headlights_0.0", "off")
    ]

    figure, axes = plt.subplots(
        1, 2,
        figsize=(8, 2.6),
        sharey=True,
        layout="constrained"
    )

    for axis, column, label, factor in [
        (axes[0], "error_mean", "Mean 3D position error (m)", 1),
        (axes[1], "mapped", "Reachable ground mapped (%)", 100)
    ]:

        drawDots(axis, [name for _, name in tests], [(
            "#257de0",
            None,
            [
                [
                    value * factor
                    for value in getValues(rows, column, test, "branches")
                ]
                for test, _ in tests
            ]
        )])
        axis.set_xlabel(label)
        axis.set_xlim(left=0)

    axes[0].set_ylim(len(tests) - 0.5, -0.5)
    axes[0].set_ylabel("Headlights")

    # the rover never moved, so a small error there says nothing
    if max(getValues(rows, "distance", "headlights_0.0")) < 1:
        axes[0].annotate(
            "did not move",
            (0, 3),
            xytext=(12, -3),
            textcoords="offset points",
            color=GRAY,
            fontsize=9
        )

    save(figure, "headlights.png")


# final maps beside the true map, with the same scale and cells
# one figure for every start point, so nothing is picked by hand
def drawMaps(part, caves, seed):

    names = ["Not seen", "Safe", "Hazard"]
    colors = ["#ffffff", "#b9d6f7", "#3a3a38"]
    maps = np.load(os.path.join(RESULTS, f"maps_{part}.npz"))

    figure, axes = plt.subplots(
        3, len(caves),
        figsize=(1.7 * len(caves), 8.5),
        layout="constrained"
    )

    for column, cave in enumerate(caves):

        truth = maps[f"truth:{cave}"]
        inside = np.argwhere(truth > 0)
        (i0, j0), (i1, j1) = inside.min(axis=0), inside.max(axis=0) + 1

        for row, (label, key) in enumerate([
            ("True cave", f"truth:{cave}"),
            ("SLAM", f"slam:{cave}:{seed}"),
            ("Odometry alone", f"odometry:{cave}:{seed}")
        ]):

            axis = axes[row, column]
            axis.imshow(
                maps[key][i0:i1, j0:j1].T,
                origin="lower",
                cmap=ListedColormap(colors),
                vmin=0,
                vmax=2,
                interpolation="nearest"
            )
            axis.set_xticks([])
            axis.set_yticks([])

            # cells are 0.5 m
            axis.plot(
                [0, 20], [-5, -5],
                color="#f47230",
                linewidth=3,
                clip_on=False
            )
            axis.set_xlim(-0.5, i1 - i0 - 0.5)
            axis.set_ylim(-0.5, j1 - j0 - 0.5)

            if row == 0:
                axis.set_title(cave, fontsize=10)

            if column == 0:
                axis.set_ylabel(label)

    figure.legend(
        handles=[
            Patch(facecolor=color, edgecolor=GRAY, label=name)
            for color, name in zip(colors, names)
        ] + [Patch(color="#f47230", label="10 m")],
        loc="outside lower center",
        ncols=4,
        frameon=False
    )
    save(figure, f"maps_{part}_{seed}.png")


# one table with the median and middle half of every test and cave
def writeSummary():

    columns = [
        "error_mean", "error_max", "error_end", "yaw_error", "height_error",
        "mapped", "hazardRecall", "hazardPrecision", "hazardIoU",
        "voxelPrecision", "voxelRecall", "voxelIoU",
        "time", "time90", "distance", "collisions", "edge_stops"
    ]
    lines = []

    for part in [
        "localization", "sensor", "frontier", "sensitivity",
        "failures", "legs", "camera"
    ]:

        rows = readRows(part)
        keys = list(dict.fromkeys(
            (row["test"], row["cave"]) for row in rows
        ))

        for test, cave in keys:

            group = [
                row for row in rows
                if (row["test"], row["cave"]) == (test, cave)
            ]
            line = {
                "part": part,
                "test": test,
                "cave": cave,
                "runs": len(group),
                "finished": sum(row["ended"] == "finished" for row in group),
                "total_collisions": sum(
                    int(row["collisions"]) for row in group
                )
            }

            for column in columns:

                values = [
                    float(row[column]) for row in group
                    if row[column] not in ("", "nan")
                ]

                if len(values) < 2:
                    line[column] = ""
                    continue

                middle, low, high = getMiddle(values)
                line[column] = f"{middle:.3g} ({low:.3g} to {high:.3g})"

            lines.append(line)

    path = os.path.join(RESULTS, "summary.csv")

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)


if __name__ == "__main__":

    drawLocalization()
    drawLegs()
    drawSensor()
    drawHeadlights()

    for seed in [200, 201, 202]:
        drawMaps("localization", CAVE_NAMES, seed)
        drawMaps("camera", ["long_tube", "branches", "hazards", "loop"], seed)

    writeSummary()
    print("Saved figures and summary.csv in", RESULTS)
