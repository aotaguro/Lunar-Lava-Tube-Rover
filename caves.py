import math


# extra test caves, all sizes are in meters
# every passage is a center line of (x, y, width) points
# the rover always fits at (0, 0)
CAVES = {

    # one straight passage with rough walls
    "straight": {
        "roughness": 0.8,
        "passages": [
            [(0, 0, 11), (0, 100, 11)]
        ]
    },

    # main passage that splits twice
    "branches": {
        "roughness": 0.6,
        "passages": [
            [(0, 0, 11), (0, 45, 11), (-25, 80, 9)],
            [(0, 45, 10), (30, 75, 9)],
            [(0, 22, 9), (35, 28, 9)]
        ]
    },

    # passage with short side pockets that go nowhere
    "dead_ends": {
        "roughness": 0.6,
        "passages": [
            [(0, 0, 10), (0, 85, 10)],
            [(0, 20, 8), (20, 20, 8)],
            [(0, 42, 8), (-20, 46, 8)],
            [(0, 65, 8), (22, 72, 8)]
        ]
    },

    # two narrow sections: the first is wide enough for the planner,
    # the second fits the rover but not the planner's safety gap
    "narrow": {
        "roughness": 0.0,
        "passages": [
            [
                (0, 0, 11), (0, 25, 11), (0, 32, 6),
                (0, 38, 6), (0, 45, 11), (0, 70, 11)
            ],
            [
                (0, 58, 9), (14, 58, 9), (20, 58, 4),
                (26, 58, 4), (34, 58, 9), (44, 58, 9)
            ]
        ]
    },

    # smooth identical walls, nothing shows how far the rover has driven
    "lookalike": {
        "roughness": 0.0,
        "passages": [
            [(0, 0, 11), (0, 120, 11)]
        ]
    }
}

CAVE_NAMES = ["lunar_tube"] + list(CAVES)


# bumps in the wall, made from waves so the cave is the same every time
def getRoughness(distance, number):

    return (
        0.5 * math.sin(distance * 0.9 + number * 2.1) +
        0.3 * math.sin(distance * 0.41 + number * 4.7) +
        0.2 * math.sin(distance * 1.7 + number * 1.3)
    )


# build the wall lines of one cave
def getCaveWalls(name, step=0.5):

    cave = CAVES[name]

    # each grid point stores its distance to the closest passage wall,
    # below zero is inside the cave
    field = {}

    for number, passage in enumerate(cave["passages"]):

        travelled = 0.0

        for (x0, y0, w0), (x1, y1, w1) in zip(passage, passage[1:]):

            length = math.hypot(x1 - x0, y1 - y0)
            count = math.ceil(length / 0.25)

            for i in range(count + 1):

                part = i / count

                radius = (w0 + (w1 - w0) * part) / 2
                radius += cave["roughness"] * getRoughness(
                    travelled + length * part,
                    number
                )

                addCircle(
                    field,
                    x0 + (x1 - x0) * part,
                    y0 + (y1 - y0) * part,
                    radius,
                    step
                )

            travelled += length

    return getContour(field, step)


# dig one round piece of passage out of the rock
def addCircle(field, x, y, radius, step):

    reach = math.ceil((radius + 1) / step)
    centerX = round(x / step)
    centerY = round(y / step)

    for gridY in range(centerY - reach, centerY + reach + 1):

        for gridX in range(centerX - reach, centerX + reach + 1):

            value = math.hypot(
                gridX * step - x,
                gridY * step - y
            ) - radius

            if value < field.get((gridX, gridY), 1.0):
                field[(gridX, gridY)] = value


# marching squares, finds the line where the field changes sign
def getContour(field, step):

    walls = []

    squares = {
        (x - offsetX, y - offsetY)
        for x, y in field
        for offsetX in (0, 1)
        for offsetY in (0, 1)
    }

    for x, y in sorted(squares):

        corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        values = [field.get(corner, 1.0) for corner in corners]
        crossing = []

        for i in range(4):

            j = (i + 1) % 4

            if (values[i] < 0) == (values[j] < 0):
                continue

            part = values[i] / (values[i] - values[j])

            crossing.append((
                (corners[i][0] + part * (corners[j][0] - corners[i][0])) * step,
                (corners[i][1] + part * (corners[j][1] - corners[i][1])) * step
            ))

        for i in range(0, len(crossing) - 1, 2):
            walls.append((crossing[i], crossing[i + 1]))

    return walls
