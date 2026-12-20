import csv
import os
import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# draws the figures from the csv files made by experiments.py
RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results"
)

CAVES = [
    "lunar_tube", "straight", "branches",
    "dead_ends", "narrow", "lookalike"
]

# each run keeps the same color and line style in every figure
STYLES = {
    "perfect": ("#00b894", ":", "Perfect position"),
    "scan_matching": ("#257de0", "-", "Scan matching (SLAM)"),
    "odometry": ("#f47230", "--", "Odometry alone")
}


def readRows(name):

    with open(os.path.join(RESULTS, name), encoding="utf-8") as file:
        return list(csv.DictReader(file))


def cleanAxis(axis, gridAxis="y"):

    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=gridAxis, color="#e5e5e2", linewidth=0.7)
    axis.set_axisbelow(True)


def save(figure, name):

    figure.savefig(
        os.path.join(RESULTS, "figures", name),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(figure)


# average position error against distance driven, one panel for each cave
def drawErrorGrowth():

    rows = readRows("localization_traces.csv")
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)

    for axis, cave in zip(axes.flat, CAVES):

        for run in ["scan_matching", "odometry"]:

            # group the points into 10 meter steps,
            # keeping one value per run so long runs do not count more
            groups = {}

            for row in rows:

                if row["run"] != run or row["cave"] != cave:
                    continue

                step = int(float(row["distance_m"]) // 10)
                key = (row["start"], row["seed"])

                groups.setdefault(step, {}).setdefault(key, []).append(
                    float(row["position_error_m"])
                )

            # stop where fewer than half of the runs are still driving
            most = max(len(group) for group in groups.values())
            steps = [
                step for step in sorted(groups)
                if len(groups[step]) >= most / 2
            ]

            values = [
                [statistics.mean(points) for points in groups[step].values()]
                for step in steps
            ]

            centers = [step * 10 + 5 for step in steps]
            middle = [statistics.median(group) for group in values]
            quarters = [statistics.quantiles(group, n=4) for group in values]

            color, line, label = STYLES[run]

            axis.plot(
                centers, middle,
                color=color, linestyle=line, linewidth=2, label=label
            )
            axis.fill_between(
                centers,
                [quarter[0] for quarter in quarters],
                [quarter[2] for quarter in quarters],
                color=color, alpha=0.15, linewidth=0
            )

        axis.set_title(cave, fontsize=10)
        axis.set_ylim(bottom=0)
        cleanAxis(axis)

    figure.supxlabel("Distance driven (m)", fontsize=10)
    figure.supylabel("Position error (m)", fontsize=10)
    figure.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 1.05)
    )
    figure.tight_layout()
    save(figure, "error_growth.png")


# median and middle half of the runs for every run name, all caves together
# standard deviation bars would reach impossible values like 110 percent
def drawComparison(experiment, columns, name):

    groups = {}

    for row in readRows(experiment + "_runs.csv"):
        groups.setdefault(row["run"], []).append(row)

    rows = list(groups)

    figure, axes = plt.subplots(
        1, len(columns),
        figsize=(3.4 * len(columns), 0.36 * len(rows) + 1.2),
        sharey=True
    )

    positions = list(range(len(rows)))[::-1]

    for axis, (column, title) in zip(axes, columns):

        quarters = [
            statistics.quantiles(
                [float(row[column]) for row in groups[run]],
                n=4,
                method="inclusive"
            )
            for run in rows
        ]

        middles = [quarter[1] for quarter in quarters]

        axis.errorbar(
            middles, positions,
            xerr=[
                [quarter[1] - quarter[0] for quarter in quarters],
                [quarter[2] - quarter[1] for quarter in quarters]
            ],
            fmt="o", color="#257de0", ecolor="#84b9f3",
            elinewidth=2, markersize=7
        )

        axis.set_yticks(positions, rows, fontsize=9)
        axis.set_xlabel(title, fontsize=9)
        axis.set_ylim(-0.6, len(rows) - 0.4)
        cleanAxis(axis, "x")

    figure.tight_layout()
    save(figure, name)


# final maps beside the true map for one example seed
def drawMaps():

    runs = ["perfect", "scan_matching", "odometry"]
    figure, axes = plt.subplots(len(runs) + 1, len(CAVES), figsize=(11, 9))

    for column, cave in enumerate(CAVES):

        for line, run in enumerate(runs):

            image = plt.imread(os.path.join(
                RESULTS,
                "maps",
                "_".join(["localization", run, cave]) + ".png"
            ))

            width = (image.shape[1] - 4) // 2

            axes[line + 1][column].imshow(
                image[:, :width], interpolation="nearest"
            )

        axes[0][column].imshow(
            image[:, width + 4:], interpolation="nearest"
        )
        axes[0][column].set_title(cave, fontsize=10)

    names = ["True map"] + [STYLES[run][2] for run in runs]

    for line, name in enumerate(names):
        axes[line][0].set_ylabel(name, fontsize=9)

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[:].set_visible(False)

    figure.tight_layout()
    save(figure, "maps.png")


if __name__ == "__main__":

    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)

    columns = [
        ("mean_position_error_m", "Mean position error (m)"),
        ("iou", "Wall IoU"),
        ("percent_mapped", "Reachable area mapped (%)")
    ]

    drawErrorGrowth()
    drawMaps()
    drawComparison("sensor", columns, "sensor_comparison.png")
    drawComparison("sensitivity", columns, "sensitivity.png")
    drawComparison(
        "frontier",
        [
            ("distance_m", "Distance driven (m)"),
            ("time_s", "Time (s)")
        ],
        "frontier_rules.png"
    )
