import os

# every worker uses one thread, because many runs happen at the same time
# this has to be set before NumPy is loaded
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import math
import time
from functools import lru_cache
from multiprocessing import Pool

import cv2
import numpy as np

from sim.caves import CAVE_NAMES, CAVES
from sim.mapping import SAFE
from sim.scoring import GroundTruth
from sim.settings import WIDE, Settings
from sim.simulation import Simulation
from sim.world import World


# seeds used for the paper, the code was only tuned with other seeds
SEEDS = range(200, 210)

# these parts use three start points in every cave, the others always start at
# the same place because they measure how far the rover gets
MANY_STARTS = ["localization", "sensor", "frontier", "camera"]

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# every part is a list of (name of the test, cave, changed settings)
def getRuns(part):

    runs = []

    # how well each way of finding the position works
    if part == "localization":

        for cave in CAVE_NAMES:
            for mode in ["slam", "slam_no_loops", "odometry", "perfect"]:
                runs.append((mode, cave, {"poseMode": mode}))

    # change one part of the lidar at a time
    elif part == "sensor":

        for cave in ["long_tube", "branches"]:
            for name, changes in [
                ("view_180", {"fieldOfView": 180.0}),
                ("view_80", {"fieldOfView": 80.0}),
                ("beams_8", {"beams": 8}),
                ("beams_32", {"beams": 32}),
                ("range_10", {"maxRange": 10.0}),
                ("noise_10cm", {"rangeNoise": 0.10})
            ]:
                runs.append((name, cave, changes))

    # which frontier to visit first, "depth" is already in localization
    elif part == "frontier":

        for cave in ["long_tube", "branches", "dead_ends"]:
            for rule in ["nearest", "deepest"]:
                runs.append((rule, cave, {"frontierRule": rule}))

    # how much the results depend on values that had to be assumed
    elif part == "sensitivity":

        normal = Settings()

        # one value at a time, in a big cave and in one with tight places
        for cave in ["long_tube", "narrow"]:
            for name, changes in [
                ("normal", {}),
                ("cell_0.35", {"cellSize": 0.35}),
                ("cell_0.75", {"cellSize": 0.75}),
                ("clearance_0.1", {"clearance": 0.1}),
                ("clearance_0.5", {"clearance": 0.5}),
                ("range_15", {"maxRange": 15.0}),
                ("range_40", {"maxRange": 40.0}),
                ("rays_90", {"raysPerBeam": 90}),
                ("rays_360", {"raysPerBeam": 360}),
                ("speed_0.5", {"speed": 0.5}),
                ("speed_2", {"speed": 2.0})
            ]:
                runs.append((name, cave, changes))

        for factor in [0.5, 2, 4]:

            runs.append((f"odometry_error_x{factor}", "long_tube", {
                name: getattr(normal, name) * factor
                for name in [
                    "encoderScaleError", "encoderNoise", "slipMean",
                    "slipNoise", "gyroBias", "gyroNoise",
                    "tiltBias", "tiltNoise"
                ]
            }))

        for slope in [15.0, 20.0]:
            runs.append((f"max_slope_{slope:.0f}", "long_tube", {
                "maxSlope": slope
            }))

    # things that break on purpose
    elif part == "failures":

        outage = {"lidarOutage": (60.0, 1e9)}

        runs += [
            ("lidar_lost", "branches", outage),
            ("lidar_lost_60s", "branches", {"lidarOutage": (60.0, 60.0)}),
            ("wheel_slip_60", "branches", {"slipEvent": (40.0, 40.0)})
        ]

    # passages of different widths with and without moving legs
    elif part == "legs":

        for cave in CAVES:

            if not cave.startswith("gap_"):
                continue

            for canChange in [True, False]:
                runs.append((
                    "legs" if canChange else "fixed_width",
                    cave,
                    {"canChangeStance": canChange}
                ))

    # only pictures, no lidar
    elif part == "camera":

        for cave in ["long_tube", "branches", "hazards", "loop"]:
            for mode in ["slam", "odometry"]:
                runs.append((mode, cave, {
                    "poseMode": mode,
                    "sensor": "camera"
                }))

        for light in [0.3, 0.1, 0.0]:
            runs.append((f"headlights_{light}", "branches", {
                "sensor": "camera",
                "headlights": light
            }))

        # the camera takes over when the lidar breaks
        runs.append(("lidar_lost_backup_camera", "branches", {
            "lidarOutage": (60.0, 1e9)
        }))

    # pictures take long to compute, so camera missions are shorter
    if part == "camera":
        for _, _, changes in runs:
            changes["timeLimit"] = 900.0

    return [
        (part, name, cave, changes, seed)
        for name, cave, changes in runs
        for seed in SEEDS
    ]


# caves do not change, so every worker builds each one only once
@lru_cache(maxsize=4)
def getWorld(cave):

    return World(cave)


@lru_cache(maxsize=8)
def getTruth(cave, cellSize, maxSlope, canChangeStance):

    return GroundTruth(getWorld(cave), Settings(
        cellSize=cellSize,
        maxSlope=maxSlope,
        canChangeStance=canChangeStance
    ))


@lru_cache(maxsize=8)
def getStarts(cave):

    return getTruth(cave, 0.5, 25.0, True).getStarts()


# one full mission, returns one row for the results file and the final map
def runMission(job):

    part, name, cave, changes, seed = job
    cv2.setNumThreads(1)
    started = time.time()

    settings = Settings(**changes)

    # the same seed always gets the same start, so tests stay comparable
    start = getStarts(cave)[seed % 3 if part in MANY_STARTS else 0]
    simulation = Simulation(getWorld(cave), settings, seed, start)
    navigator, rover = simulation.navigator, simulation.rover

    if name == "lidar_lost_backup_camera":
        simulation.addBackupCamera()

    # safe ground in the map over time, and how far the rover got
    area = []
    scans = 0
    farthest = 0.0

    while not simulation.isDone():

        simulation.step()
        farthest = max(
            farthest,
            math.hypot(rover.x - start[0], rover.y - start[1])
        )

        if simulation.scanNumber != scans:
            scans = simulation.scanNumber
            area.append((
                simulation.time,
                int((navigator.ground == SAFE).sum())
            ))

    trace = np.array(simulation.trace)
    truth = getTruth(
        cave,
        settings.cellSize,
        settings.maxSlope,
        settings.canChangeStance
    )
    truth.setStart(start[:2])
    scores = truth.score(navigator)
    hazards = scores.pop("hazards")

    # time until 90 percent of the final map was there
    most = max(cells for _, cells in area)
    time90 = next(when for when, cells in area if cells >= 0.9 * most)

    if simulation.camera is not None:
        simulation.camera.close()

    row = {
        "part": part,
        "test": name,
        "cave": cave,
        "seed": seed,
        "start": seed % 3 if part in MANY_STARTS else 0,
        "ended": (
            rover.lost or
            (navigator.events[-1][1] if navigator.finished else "") or
            ("stopped" if navigator.stopped else "out of time")
        ),
        "time": round(simulation.time, 1),
        "time90": round(time90, 1),
        "distance": round(rover.distanceDriven, 2),
        "farthest": round(farthest, 2),
        "collisions": rover.collisions,
        "edge_stops": rover.edgeStops,
        "error_mean": round(trace[:, 2].mean(), 4),
        "error_rmse": round(math.sqrt((trace[:, 2] ** 2).mean()), 4),
        "error_max": round(trace[:, 2].max(), 4),
        "error_end": round(trace[-1, 2], 4),
        "height_error": round(trace[:, 3].mean(), 4),
        "yaw_error": round(trace[:, 4].mean(), 3),
        "tilt_error": round(trace[:, 5].mean(), 3),
        "loops": navigator.estimator.loopsClosed,
        "weak_share": round(navigator.weakScans / max(1, navigator.scans), 3),
        **{key: round(value, 4) for key, value in scores.items()},
        "hazard_found": ";".join(
            f"{hazard['kind']}:{hazard['seen']:.2f}:"
            f"{hazard['found']:.2f}:{hazard['missed']:.2f}"
            for hazard in hazards
        ),
        "events": ";".join(
            f"{when:.0f} {text}" for when, text in navigator.events
        ),
        "seconds": round(time.time() - started, 1)
    }

    return row, navigator.map.getGround(WIDE), truth.ground["wide"]


# saved missions of the other caves, used when only one cave is run again
def readOtherCaves(part, cave, wanted):

    path = os.path.join(RESULTS, f"runs_{part}.csv")

    with open(path, encoding="utf-8", newline="") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["cave"] in wanted and row["cave"] != cave
        ]

    for row in rows:
        row["seed"] = int(row["seed"])

    path = os.path.join(RESULTS, f"maps_{part}.npz")
    maps = {}

    if os.path.exists(path):
        with np.load(path) as saved:
            maps = {
                name: saved[name] for name in saved.files
                if name.split(":")[1] in wanted
                and name.split(":")[1] != cave
            }

    return rows, maps


def main():

    parser = argparse.ArgumentParser(
        description="Run the experiments and save one row for each mission"
    )
    parser.add_argument("part", choices=[
        "localization", "sensor", "frontier", "sensitivity",
        "failures", "legs", "camera"
    ])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--cave",
        choices=list(CAVES),
        help="only run this cave and keep the saved missions of the others"
    )

    options = parser.parse_args()
    allJobs = getRuns(options.part)
    jobs = [job for job in allJobs if options.cave in (None, job[2])]
    rows = []
    maps = {}

    if not jobs:
        parser.error("this part does not use that cave")

    # read first, so a missing file is noticed before hours of driving
    if options.cave:
        others, maps = readOtherCaves(
            options.part, options.cave, {job[2] for job in allJobs}
        )

    with Pool(options.workers) as pool:

        for row, ground, truth in pool.imap_unordered(runMission, jobs):

            rows.append(row)

            # final maps, to draw them beside the true map
            if options.part in ("localization", "camera"):
                name = f"{row['test']}:{row['cave']}:{row['seed']}"
                maps[name] = ground
                maps[f"truth:{row['cave']}"] = truth

            print(
                len(rows), "/", len(jobs),
                row["test"], row["cave"], row["seed"], row["ended"],
                flush=True
            )

    if options.cave:
        rows += others

    # workers finish in any order, so sort before saving
    order = {
        (name, cave, seed): number
        for number, (_, name, cave, _, seed) in enumerate(allJobs)
    }
    rows.sort(key=lambda row: order[row["test"], row["cave"], row["seed"]])

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"runs_{options.part}.csv")

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    if maps:
        np.savez_compressed(
            os.path.join(RESULTS, f"maps_{options.part}.npz"),
            **maps
        )

    print("Saved", path)


if __name__ == "__main__":
    main()
