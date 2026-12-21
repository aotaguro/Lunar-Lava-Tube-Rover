import math

import numpy as np


# distance between mesh points in meters
MESH_STEP = 0.25


# test caves, all sizes are in meters
# every passage is a center line of (x, y, width) points and the rover starts at (0, 0)
# bumps: height of floor waves, rough: size of small surface detail
# rocks: number of random rocks, hazards: planted on purpose and scored one by one
# height: from floor to ceiling, slopes: (y, floor height) points joined by smooth ramps
CAVES = {

    # long winding tube, the three ramps get steeper: about 11, 16 and 20 degrees
    "long_tube": {
        "bumps": 0.4, "rough": 0.12, "rocks": 16, "height": 8.0,
        "slopes": [
            (14, 0), (44, -4.0), (52, -4.0), (76, 0.6), (84, 0.6), (110, -5.7)
        ],
        "passages": [
            [
                (0, 0, 16), (-10, 30, 18), (-34, 50, 14),
                (-40, 78, 17), (-18, 102, 15), (-14, 135, 18)
            ]
        ]
    },

    # one straight passage with rough walls
    "straight": {
        "bumps": 0.5, "rough": 0.12, "rocks": 10,
        "passages": [
            [(0, 0, 11), (0, 70, 11)]
        ]
    },

    # main passage that splits twice
    "branches": {
        "bumps": 0.5, "rough": 0.12, "rocks": 8,
        "passages": [
            [(0, 0, 11), (0, 40, 11), (-22, 65, 9)],
            [(0, 40, 10), (24, 62, 9)],
            [(0, 18, 9), (28, 23, 9)]
        ]
    },

    # side pockets that go nowhere
    "dead_ends": {
        "bumps": 0.4, "rough": 0.12, "rocks": 6,
        "passages": [
            [(0, 0, 10), (0, 65, 10)],
            [(0, 18, 8), (18, 18, 8)],
            [(0, 36, 8), (-18, 40, 8)],
            [(0, 54, 8), (18, 60, 8)]
        ]
    },

    # passage that comes back to where it started, used to test loop closure
    "loop": {
        "bumps": 0.5, "rough": 0.12, "rocks": 8,
        "passages": [
            [
                (0, 0, 9), (0, 20, 9), (12, 38, 9), (32, 40, 9),
                (44, 22, 9), (34, 2, 9), (14, -4, 9), (0, 0, 9)
            ]
        ]
    },

    # smooth identical walls, nothing shows how far the rover has driven
    "lookalike": {
        "bumps": 0.0, "rough": 0.0, "rocks": 0,
        "passages": [
            [(0, 0, 10), (0, 80, 10)]
        ]
    },

    # two rooms behind narrow sections, only the first fits the wide stance
    "narrow": {
        "bumps": 0.2, "rough": 0.04, "rocks": 0, "sharpWalls": True,
        "passages": [
            [
                (0, 0, 9), (0, 14, 9), (0, 18, 4.4), (0, 24, 4.4),
                (0, 28, 9), (0, 38, 9), (0, 42, 3.0), (0, 48, 3.0),
                (0, 52, 9), (0, 62, 9)
            ]
        ]
    },

    # every kind of 3D hazard, most of them are invisible to a flat scan
    "hazards": {
        "bumps": 0.2, "rough": 0.06, "rocks": 0,
        "passages": [
            [(0, 0, 13), (0, 75, 13)]
        ],
        "hazards": [
            {"kind": "low_rock", "x": -2.5, "y": 9, "radius": 0.9, "height": 0.6},
            {"kind": "low_rock", "x": 3.0, "y": 14, "radius": 1.1, "height": 0.8},
            {"kind": "low_rock", "x": 0.0, "y": 21, "radius": 0.8, "height": 0.6},
            {"kind": "overhang", "x": 3.2, "y": 28, "radius": 1.8, "height": 0.9},
            {"kind": "overhang", "x": -3.2, "y": 34, "radius": 1.8, "height": 1.2},
            {"kind": "drop_off", "x": 2.5, "y": 42, "radius": 2.0, "height": 3.0},
            {"kind": "drop_off", "x": -3.0, "y": 50, "radius": 1.6, "height": 2.0},
            {"kind": "steep_slope", "x": 3.0, "y": 58, "radius": 2.2, "height": 1.9},
            {"kind": "steep_slope", "x": -3.0, "y": 66, "radius": 2.0, "height": 1.7}
        ]
    }
}


# passage that narrows to one width, used to compare the two stances
for passageWidth in [1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4]:

    CAVES["gap_" + str(passageWidth)] = {
        "bumps": 0.0, "rough": 0.03, "rocks": 0, "sharpWalls": True,
        "passages": [
            [
                (0, 0, 8), (0, 9, 8), (0, 11, passageWidth),
                (0, 17, passageWidth), (0, 19, 8), (0, 27, 8)
            ]
        ]
    }


CAVE_NAMES = [name for name in CAVES if not name.startswith("gap_")]


# smooth random surface between -1 and 1, the same seed gives the same surface
def getNoise(x, y, size, seed):

    table = np.random.default_rng(seed).uniform(-1, 1, (64, 64))

    x = x / size
    y = y / size
    ix = np.floor(x).astype(int)
    iy = np.floor(y).astype(int)

    # smooth step so there are no sharp lines between table values
    fx = x - ix
    fy = y - iy
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)

    def get(a, b):
        return table[a % 64, b % 64]

    return (
        get(ix, iy) * (1 - fx) * (1 - fy) +
        get(ix + 1, iy) * fx * (1 - fy) +
        get(ix, iy + 1) * (1 - fx) * fy +
        get(ix + 1, iy + 1) * fx * fy
    )


# how far every grid point is inside the cave, below zero is rock
def getDepth(cave, x, y):

    depth = np.full(x.shape, -1.0)

    for number, passage in enumerate(cave["passages"]):

        travelled = 0.0

        for (x0, y0, w0), (x1, y1, w1) in zip(passage, passage[1:]):

            length = math.hypot(x1 - x0, y1 - y0)
            count = math.ceil(length / 0.25)

            for i in range(count + 1):

                part = i / count
                along = travelled + length * part
                radius = (w0 + (w1 - w0) * part) / 2

                # slow changes in width, smooth caves have none
                if cave["rough"] > 0.05:
                    radius += 0.6 * math.sin(along * 0.7 + number * 2)
                    radius += 0.4 * math.sin(along * 0.31 + number * 5)

                centerX = x0 + (x1 - x0) * part
                centerY = y0 + (y1 - y0) * part

                # only touch the part of the grid near this circle
                rows = slice(
                    *np.searchsorted(
                        x[:, 0],
                        [centerX - radius - 1, centerX + radius + 1]
                    )
                )
                columns = slice(
                    *np.searchsorted(
                        y[0],
                        [centerY - radius - 1, centerY + radius + 1]
                    )
                )

                inside = radius - np.hypot(
                    x[rows, columns] - centerX,
                    y[rows, columns] - centerY
                )

                depth[rows, columns] = np.maximum(
                    depth[rows, columns],
                    inside
                )

            travelled += length

    return depth


# floor height of the long ramps, flat before the first and after the last point
def getRamps(slopes, y):

    height = np.full(y.shape, float(slopes[0][1]))

    for (y0, height0), (y1, height1) in zip(slopes, slopes[1:]):

        part = np.clip((y - y0) / (y1 - y0), 0, 1)
        height += (height1 - height0) * part * part * (3 - 2 * part)

    return height


# make the floor and ceiling heights of one cave
def getHeights(name):

    cave = CAVES[name]

    points = [point for passage in cave["passages"] for point in passage]
    margin = max(point[2] for point in points) / 2 + 3

    xs = np.arange(
        min(point[0] for point in points) - margin,
        max(point[0] for point in points) + margin,
        MESH_STEP
    )
    ys = np.arange(
        min(point[1] for point in points) - margin,
        max(point[1] for point in points) + margin,
        MESH_STEP
    )

    x, y = np.meshgrid(xs, ys, indexing="ij")
    depth = getDepth(cave, x, y)

    floor = (
        cave["bumps"] * getNoise(x, y, 11, 1) +
        cave["rough"] * 0.5 * getNoise(x, y, 1.3, 2)
    )

    if "slopes" in cave:
        floor = floor + getRamps(cave["slopes"], y)

    # the ceiling comes down quickly near the walls and touches the floor there
    wall = 0.6 if cave.get("sharpWalls") else 2.5
    side = np.clip(depth / wall, 0, 1)

    ceiling = floor + (1 - (1 - side) ** 3) * (
        cave.get("height", 5.0) + cave["rough"] * (
            5 * getNoise(x, y, 6, 3) +
            2 * getNoise(x, y, 1.7, 4)
        )
    )

    for hazard in getRandomRocks(cave) + cave.get("hazards", []):

        distance = np.hypot(x - hazard["x"], y - hazard["y"])
        inside = distance < hazard["radius"]
        height = hazard["height"]

        if hazard["kind"] == "low_rock":

            shape = np.sqrt(
                np.clip(1 - (distance / hazard["radius"]) ** 2, 0, 1)
            )
            floor = floor + height * shape

        elif hazard["kind"] == "drop_off":

            floor = np.where(inside, floor - height, floor)

        elif hazard["kind"] == "steep_slope":

            # cone with about a 41 degree slope
            floor = floor + np.clip(
                height * (1 - distance / hazard["radius"]),
                0,
                None
            )

        elif hazard["kind"] == "overhang":

            ceiling = np.where(
                inside,
                np.minimum(ceiling, floor + height),
                ceiling
            )

    ceiling = np.maximum(ceiling, floor)

    return xs, ys, floor, ceiling, depth


# rocks beside the middle of the passage, the same every time
def getRandomRocks(cave):

    random = np.random.default_rng(7)
    rocks = []

    for _ in range(cave["rocks"]):

        passage = cave["passages"][random.integers(len(cave["passages"]))]
        i = random.integers(len(passage) - 1)
        x0, y0, width, *_ = passage[i]
        x1, y1, *_ = passage[i + 1]

        part = random.uniform(0.15, 0.95)
        x = x0 + (x1 - x0) * part + random.uniform(-0.35, 0.35) * width
        y = y0 + (y1 - y0) * part + random.uniform(-0.1, 0.1) * width

        # keep the start clear
        if math.hypot(x, y) < 6:
            continue

        rocks.append({
            "kind": "low_rock",
            "x": x,
            "y": y,
            "radius": random.uniform(0.6, 1.2),
            "height": random.uniform(0.5, 1.2)
        })

    return rocks
