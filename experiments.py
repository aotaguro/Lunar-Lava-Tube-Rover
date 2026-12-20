import argparse
import csv
import math
import os
import random
import statistics
from multiprocessing import Pool

from panda3d.core import Filename, NodePath, PNMImage

from caves import CAVE_NAMES
from ground_truth import GroundTruth
from metrics import scoreMap
from settings import FORWARD_SENSOR, Settings
from simulation import Simulation
from world import World


RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results"
)

# reported runs start at seed 100, the seeds used for tuning were 1000 to 1005
FIRST_SEED = 100

ALL_STARTS = [0, 1, 2]


# every experiment is: (caves, start points, {run name: changed settings})
# each run name only changes the settings that are listed
EXPERIMENTS = {

    # SLAM against the two reference runs
    "localization": (CAVE_NAMES, ALL_STARTS, {
        "perfect": {"poseMode": "perfect"},
        "scan_matching": {},
        "odometry": {"poseMode": "odometry"}
    }),

    # change one sensor setting at a time
    "sensor": (CAVE_NAMES, ALL_STARTS, {
        "omnidirectional": {},
        "only_range_18": {"maxDistance": 18.0},
        "only_45_rays": {"numRays": 45},
        "only_view_80": {"fieldOfView": 80.0},
        "forward_all_three": FORWARD_SENSOR
    }),

    # frontier rules, perfect pose so only the rule is compared
    "frontier": (CAVE_NAMES, ALL_STARTS, {
        "depth": {"poseMode": "perfect"},
        "nearest": {"poseMode": "perfect", "frontierRule": "nearest"},
        "deepest": {"poseMode": "perfect", "frontierRule": "deepest"}
    }),

    # sensitivity check around the default settings
    "sensitivity": (CAVE_NAMES, [0], {
        "default": {},
        "cell_0.25": {"cellSize": 0.25},
        "cell_1.0": {"cellSize": 1.0},
        "clearance_0.0": {"clearance": 0.0},
        "clearance_0.5": {"clearance": 0.5},
        "clearance_1.0": {"clearance": 1.0},
        "range_12": {"maxDistance": 12.0},
        "range_40": {"maxDistance": 40.0},
        "rays_36": {"numRays": 36},
        "rays_144": {"numRays": 144},
        "speed_0.5": {"speed": 0.5, "timeLimit": 3600.0},
        "speed_1.0": {"speed": 1.0, "timeLimit": 1800.0},
        "speed_4.0": {"speed": 4.0}
    }),

    # two failure cases from the failure table
    "failures": (["lunar_tube", "branches"], [0], {
        "normal": {},
        "lidar_lost_no_backup": {"lidarOutage": (20, 9999), "timeLimit": 300.0},
        "lidar_lost_with_backup": {
            "lidarOutage": (20, 9999),
            "useBackupSensor": True
        },
        "lidar_lost_10_seconds": {"lidarOutage": (20, 10)},
        "slip_scan_matching": {"slipEvent": (20, 10)},
        "slip_odometry": {"slipEvent": (20, 10), "poseMode": "odometry"}
    })
}


# caves are slow to build, so every worker keeps the ones it already made
worlds = {}
truths = {}


def getWorld(cave):

    if cave not in worlds:
        worlds[cave] = World(NodePath("render"), cave)

    return worlds[cave]


def getTruth(cave, settings):

    key = (cave, settings.cellSize)

    if key not in truths:
        truths[key] = GroundTruth(getWorld(cave), settings)

    return truths[key]


# do one run and return one row of results
def runOne(job):

    experiment, name, changes, cave, start, seed, saveExtra = job

    settings = Settings(**changes)
    world = getWorld(cave)
    truth = getTruth(cave, settings)

    # start points come from the default settings,
    # so every run name starts in the same places
    defaults = Settings()
    x, y = getTruth(cave, defaults).getStartPoint(start, defaults)
    heading = random.Random(seed).uniform(-math.pi, math.pi)

    simulation = Simulation(world, settings, seed, (x, y, heading))
    simulation.run()

    rover = simulation.active
    errors = [row[2] for row in simulation.trace]

    row = {
        "experiment": experiment,
        "run": name,
        "cave": cave,
        "start": start,
        "seed": seed,

        # the rover itself decided that nothing was left to explore
        "finished": int(rover.finished),

        "time_s": simulation.time,
        "distance_m": simulation.rover.distanceDriven,
        "collisions": simulation.collisions,
        "recovery_steps": rover.pathFollower.recoveryMoves,
        "mean_position_error_m": sum(errors) / len(errors),
        "max_position_error_m": max(errors),
        "final_position_error_m": errors[-1],
        "final_heading_error_deg": simulation.trace[-1][3]
    }

    row.update(scoreMap(rover.map, truth))

    # finished and also mapped nearly everything that could be reached
    row["complete"] = int(rover.finished and row["percent_mapped"] >= 95)

    row["events"] = "; ".join(
        str(round(time, 1)) + "s " + text
        for time, text in rover.events
    )

    if saveExtra:
        saveMaps(rover.map, truth, "_".join([experiment, name, cave]))

    trace = [
        [experiment, name, cave, start, seed] + list(point)
        for point in simulation.trace[::5]
    ] if experiment in ("localization", "failures") else []

    simulation.rover.getModel().removeNode()

    return row, trace


# picture with the rover's map on the left and the true map on the right
# both halves have the same scale and grid size
def saveMaps(gridMap, truth, name):

    width = gridMap.width
    height = gridMap.height

    image = PNMImage(width * 2 + 4, height)
    image.fill(1, 1, 1)

    for y in range(height):

        for x in range(width):

            cell = gridMap.getGrid()[y][x]
            shade = {-1: 0.6, 0: 0.95, 1: 0.0}[cell]
            image.setXel(x, height - 1 - y, shade, shade, shade)

            shade = 0.6

            if (x, y) in truth.walls:
                shade = 0.0
            elif (x, y) in truth.free:
                shade = 0.95

            image.setXel(
                x + width + 4,
                height - 1 - y,
                shade,
                shade,
                shade
            )

    path = os.path.join(RESULTS, "maps", name + ".png")
    image.write(Filename.fromOsSpecific(path))


def writeRows(name, header, rows):

    path = os.path.join(RESULTS, name)

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


# average and standard deviation for every run name and cave
def summarize(rows):

    groups = {}

    for row in rows:
        for cave in (row["cave"], "all"):
            groups.setdefault((row["run"], cave), []).append(row)

    skip = {"experiment", "run", "cave", "start", "seed", "events"}
    names = [name for name in rows[0] if name not in skip]

    header = ["run", "cave", "runs"]

    for name in names:
        header += [name + "_mean", name + "_sd"]

    table = []

    for (run, cave), group in groups.items():

        line = [run, cave, len(group)]

        for name in names:

            values = [row[name] for row in group]

            line += [
                round(statistics.mean(values), 4),
                round(statistics.stdev(values), 4) if len(values) > 1 else 0
            ]

        table.append(line)

    return header, table


def runExperiment(experiment, seeds, workers):

    caves, starts, runs = EXPERIMENTS[experiment]

    jobs = [
        (
            experiment, name, changes, cave, start, seed,
            start == starts[0] and seed == FIRST_SEED
        )
        for cave in caves
        for name, changes in runs.items()
        for start in starts
        for seed in range(FIRST_SEED, FIRST_SEED + seeds)
    ]

    with Pool(workers) as pool:
        results = pool.map(runOne, jobs, chunksize=2)

    rows = [row for row, _ in results]
    traces = [point for _, trace in results for point in trace]

    writeRows(
        experiment + "_runs.csv",
        rows[0].keys(),
        [row.values() for row in rows]
    )

    header, table = summarize(rows)
    writeRows(experiment + "_summary.csv", header, table)

    if traces:

        writeRows(
            experiment + "_traces.csv",
            [
                "experiment", "run", "cave", "start", "seed", "time_s",
                "distance_m", "position_error_m", "heading_error_deg"
            ],
            [
                [
                    round(value, 4) if isinstance(value, float) else value
                    for value in point
                ]
                for point in traces
            ]
        )

    print(experiment, "finished,", len(rows), "runs")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment",
        choices=list(EXPERIMENTS) + ["all"]
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2)
    )

    arguments = parser.parse_args()

    os.makedirs(os.path.join(RESULTS, "maps"), exist_ok=True)

    names = (
        list(EXPERIMENTS)
        if arguments.experiment == "all"
        else [arguments.experiment]
    )

    for name in names:
        runExperiment(name, arguments.seeds, arguments.workers)
