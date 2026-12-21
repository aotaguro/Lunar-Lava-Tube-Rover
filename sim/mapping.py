import math

import numpy as np


UNKNOWN = 0
SAFE = 1
HAZARD = 2


# 3D map of small boxes (voxels), plus a ground map worked out from it
class VoxelMap:

    # bounds are the lowest and highest corner in meters
    def __init__(self, bounds, settings):

        self.settings = settings

        # boxes are square on the ground and 0.25 m tall with the default size
        self.cell = settings.cellSize
        self.cellZ = settings.cellSize / 2
        self.size = np.array([self.cell, self.cell, self.cellZ])
        self.origin = np.floor(bounds[0] / self.size) * self.size
        self.shape = tuple(
            np.ceil((bounds[1] - self.origin) / self.size).astype(int) + 1
        )

        # how strongly a hit or a pass changes a voxel (log-odds)
        self.hitStep = 0.9
        self.missStep = -0.25
        self.lowest = -2.0
        self.highest = 3.5

        self.clear()

    def clear(self):

        self.logOdds = np.zeros(self.shape, np.float32)

        # used to get floor heights more exact than one voxel
        self.heightSum = np.zeros(self.shape, np.float32)
        self.hits = np.zeros(self.shape, np.uint16)

        ground = self.shape[:2]
        self.floor = np.full(ground, np.nan, np.float32)

        # space above the floor, and height of things standing on the floor
        self.headroom = np.full(ground, np.inf, np.float32)
        self.bump = np.zeros(ground, np.float32)

        # lowest thing seen in every cell, and the top of what stands on it
        self.lowestHit = np.full(ground, np.nan, np.float32)
        self.wallTop = np.full(ground, np.nan, np.float32)

        # hazards that are being checked again
        self.erased = []

        # ground where the rover bumped into something it did not see
        # stored as the width of the narrowest stance that bumped there
        self.touched = np.full(ground, np.inf)

        # ground the rover has already stood on
        self.stoodOn = np.zeros(ground, bool)

    # ground cell that holds a world position
    def toCell(self, x, y):

        return (
            int((x - self.origin[0]) // self.cell),
            int((y - self.origin[1]) // self.cell)
        )

    # world position of the middle of a ground cell
    def toWorld(self, i, j):

        return (
            self.origin[0] + (i + 0.5) * self.cell,
            self.origin[1] + (j + 0.5) * self.cell
        )

    # voxel number of every point, points outside the map are removed
    def toVoxels(self, points):

        index = np.floor((points - self.origin) / self.size).astype(np.int64)
        inside = np.all((index >= 0) & (index < self.shape), axis=1)

        return np.ravel_multi_index(index[inside].T, self.shape), inside

    # add one scan, points are in world coordinates
    def addScan(self, start, points):

        if len(points) == 0:
            return

        hit, inside = self.toVoxels(points)

        # sample the space between the sensor and each hit
        # stop early so the wall itself is not erased by rays along it
        lines = points - start
        lengths = np.linalg.norm(lines, axis=1)
        step = self.cell * 0.7
        count = np.maximum(((lengths - 0.6) / step).astype(int), 0)

        ray = np.repeat(np.arange(len(points)), count)
        first = np.repeat(np.cumsum(count) - count, count)
        along = (np.arange(len(ray)) - first + 0.5) * step

        passed, _ = self.toVoxels(
            start + lines[ray] * (along / lengths[ray])[:, None]
        )

        logOdds = self.logOdds.ravel()
        hitVoxels = np.unique(hit)
        missVoxels = np.setdiff1d(np.unique(passed), hitVoxels, True)

        logOdds[missVoxels] = np.maximum(
            logOdds[missVoxels] + self.missStep,
            self.lowest
        )
        logOdds[hitVoxels] = np.minimum(
            logOdds[hitVoxels] + self.hitStep,
            self.highest
        )

        np.add.at(self.heightSum.ravel(), hit, points[inside, 2])
        np.add.at(self.hits.ravel(), hit, 1)

        # only the columns touched by this scan need a new floor height
        columns = np.unique(
            np.concatenate([hitVoxels, missVoxels]) // self.shape[2]
        )
        self.updateColumns(columns)

    # find the floor, headroom and bumps in some ground cells
    def updateColumns(self, columns):

        i, j = np.unravel_index(columns, self.shape[:2])
        logOdds = self.logOdds[i, j]
        hits = self.hits[i, j]
        rows = np.arange(len(columns))
        depth = self.shape[2]

        wall = (logOdds > 0) & (hits > 0)
        free = logOdds < 0

        # a floor has open space just above it, a ceiling does not
        openAbove = np.zeros_like(free)

        for up in (1, 2, 3):
            openAbove[:, :-up] |= free[:, up:]

        isFloor = wall & openAbove
        found = isFloor.any(axis=1)
        k = isFloor.argmax(axis=1)

        # the surface can be split between two voxels
        above = np.minimum(k + 1, depth - 1)
        heights = self.heightSum[i, j]
        useAbove = wall[rows, above]
        total = hits[rows, k] + hits[rows, above] * useAbove

        floor = np.divide(
            heights[rows, k] + heights[rows, above] * useAbove,
            total,
            out=np.full(len(columns), np.nan, np.float32),
            where=found & (total > 0)
        )

        # height of filled voxels directly on top of the floor
        level = np.arange(depth)[None, :]
        emptyAbove = ~wall & (level > k[:, None])
        top = np.where(
            emptyAbove.any(axis=1),
            emptyAbove.argmax(axis=1),
            depth
        )

        # first filled voxel above that open space
        roof = wall & (level > top[:, None])
        roofHeight = np.where(
            roof.any(axis=1),
            self.origin[2] + roof.argmax(axis=1) * self.cellZ,
            np.inf
        )

        # places the rover stood on keep the height from its own wheels
        # until the sensor sees them
        keep = self.stoodOn[i, j] & ~found
        floor = np.where(keep, self.floor[i, j], floor)

        lowest = wall.argmax(axis=1)
        close = wall & (level <= lowest[:, None] + 2 / self.cellZ)
        highest = depth - 1 - close[:, ::-1].argmax(axis=1)
        seen = wall.any(axis=1)

        self.lowestHit[i, j] = np.where(
            seen,
            self.origin[2] + lowest * self.cellZ,
            np.nan
        )
        self.wallTop[i, j] = np.where(
            seen,
            self.origin[2] + (highest + 1) * self.cellZ,
            np.nan
        )

        self.floor[i, j] = floor
        self.headroom[i, j] = roofHeight - floor
        self.bump[i, j] = np.where(
            found,
            (top - k - 1) * self.cellZ,
            0
        )

    # the sensor cannot see under the rover, but the wheels touch that ground
    def addFootprint(self, rotation, position, stance):

        forward, side = np.meshgrid(
            np.arange(-stance.length / 2, stance.length / 2 + 0.01, 0.2),
            np.arange(-stance.width / 2, stance.width / 2 + 0.01, 0.2)
        )

        points = np.stack(
            [forward.ravel(), side.ravel(), np.zeros(forward.size)],
            axis=1
        ) @ rotation.T + position

        self.addGround(points)

    # round flat area around the starting point
    def addLanding(self, rotation, position, size):

        forward, side = np.meshgrid(
            np.arange(-size, size + 0.01, 0.2),
            np.arange(-size, size + 0.01, 0.2)
        )
        inside = np.hypot(forward, side) <= size

        self.addGround(np.stack(
            [forward[inside], side[inside], np.zeros(inside.sum())],
            axis=1
        ) @ rotation.T + position)

    # add ground that is known without seeing it
    def addGround(self, points):

        for x, y, z in points:

            i, j = self.toCell(x, y)

            if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
                continue

            if np.isnan(self.floor[i, j]):
                self.floor[i, j] = z
                self.headroom[i, j] = np.inf
                self.bump[i, j] = 0

            self.stoodOn[i, j] = True

    # decide for every ground cell if the rover can drive on it
    def getGround(self, stance):

        ground = classifyGround(
            fillGaps(self.floor, self.settings.maxStep),
            self.headroom,
            self.bump,
            stance.height,
            self.settings
        )
        ground[self.touched <= stance.width] = HAZARD

        return ground

    def getLayers(self):

        return [
            self.logOdds, self.hits, self.heightSum, self.floor,
            self.headroom, self.bump, self.lowestHit, self.wallTop
        ]

    # put back erased hazards that were not measured again
    def restoreHazards(self):

        for near, saved in self.erased:

            lost = np.isnan(self.floor[near])

            for layer, values in zip(self.getLayers(), saved):

                current = layer[near]
                current[lost] = values[lost]
                layer[near] = current

        self.erased = []

    # erase hazards near one cell, so the next scans decide again
    def forgetHazards(self, ground, i, j, size):

        rows, columns = np.indices(ground.shape)
        near = np.hypot(rows - i, columns - j) * self.cell < size
        near &= ground == HAZARD

        # keep the old values in case these cells are never seen again
        self.erased.append(
            (near, [layer[near] for layer in self.getLayers()])
        )

        self.logOdds[near] = 0
        self.hits[near] = 0
        self.heightSum[near] = 0
        self.floor[near] = np.nan
        self.headroom[near] = np.inf
        self.bump[near] = 0
        self.lowestHit[near] = np.nan
        self.wallTop[near] = np.nan

    # safe cells beside unseen ground that could continue
    # if a wall was seen right there, the unseen part is only rock
    def getEdges(self, ground):

        unknown = ground == UNKNOWN
        edges = np.zeros_like(unknown)

        for di in (-1, 0, 1):

            for dj in (-1, 0, 1):

                low = shift(self.lowestHit, di, dj, np.nan) - self.floor
                top = shift(self.wallTop, di, dj, np.nan) - self.floor
                isWall = (low > -0.5) & (low < 2.0) & (top > 0.6)

                edges |= shift(unknown, di, dj, False) & ~isWall

        return edges & (ground == SAFE)

    # remember places from the bump sensor
    def addTouched(self, points):

        for x, y, width in points:

            i, j = self.toCell(x, y)

            if 0 <= i < self.shape[0] and 0 <= j < self.shape[1]:
                self.touched[i, j] = min(self.touched[i, j], width)

    # middle of every voxel believed to be filled
    def getWallPoints(self):

        index = np.argwhere((self.logOdds > 0) & (self.hits > 0))

        return self.origin + (index + 0.5) * self.size


# value of the neighbor cell in one direction, missing outside the map
def shift(values, di, dj, missing):

    result = np.full_like(values, missing)

    result[
        max(0, -di):values.shape[0] - max(0, di),
        max(0, -dj):values.shape[1] - max(0, dj)
    ] = values[
        max(0, di):values.shape[0] + min(0, di),
        max(0, dj):values.shape[1] + min(0, dj)
    ]

    return result


# rays hit the ground in rings, which can skip one cell between them
# a single missing cell is filled if the ground on both sides fits together
# wider gaps stay unknown, because they can be real holes
def fillGaps(floor, maxStep):

    missing = np.isnan(floor)
    filled = floor.copy()

    for di, dj in [(1, 0), (0, 1), (1, 1), (1, -1)]:

        one = shift(floor, di, dj, np.nan)
        other = shift(floor, -di, -dj, np.nan)
        fits = np.isnan(filled) & (np.abs(one - other) < maxStep)
        filled[fits] = (one[fits] + other[fits]) / 2

    return np.where(missing, filled, floor)


# same rule for the rover's map and for the true cave
def classifyGround(floor, headroom, bump, roverHeight, settings):

    cell = settings.cellSize

    # cells the rover cannot stand in by themselves, like a wall seen from
    # far away that looks like a high floor with almost no space above
    # they are left out of the slope and step tests, or every cell beside
    # a wall would look like the bottom of a cliff
    blocked = (bump > 0.5) | (headroom < roverHeight + 0.15)
    floor, original = np.where(blocked, np.nan, floor), floor

    # slope in both directions from whichever neighbors are known
    slopes = []

    for di, dj in [(1, 0), (0, 1)]:

        ahead = shift(floor, di, dj, np.nan) - floor
        behind = floor - shift(floor, -di, -dj, np.nan)

        slope = np.where(
            np.isnan(ahead),
            behind,
            np.where(np.isnan(behind), ahead, (ahead + behind) / 2)
        )
        slopes.append(np.nan_to_num(slope))

    steep = np.hypot(*slopes) / cell > math.tan(
        math.radians(settings.maxSlope)
    )

    # a step is a neighbor that does not fit the slope
    step = np.zeros_like(floor)

    for di in (-1, 0, 1):

        for dj in (-1, 0, 1):

            expected = floor + slopes[0] * di + slopes[1] * dj
            gap = np.abs(shift(floor, di, dj, np.nan) - expected)
            step = np.fmax(step, gap)

    danger = steep | (step > settings.maxStep) | blocked

    return np.where(
        np.isnan(original),
        UNKNOWN,
        np.where(danger, HAZARD, SAFE)
    ).astype(np.uint8)
