import math

import numpy as np

from sim.caves import CAVES
from sim.mapping import HAZARD, SAFE, UNKNOWN, VoxelMap, classifyGround, shift
from sim.planning import FreeSpace
from sim.rover import Rover
from sim.settings import COMPACT, WIDE


# true answers for one cave, compared with the rover's map after a run
class GroundTruth:

    def __init__(self, world, settings, start=(0.0, 0.0)):

        self.world = world
        self.settings = settings

        # an empty map is only used to get the same cells as the rover
        self.map = VoxelMap(world.getBounds(), settings)

        self.measureHeights()

        self.ground = {
            stance.name: self.classify(stance)
            for stance in (WIDE, COMPACT)
        }

        self.setStart(start)
        self.createVoxels()

    # places the rover can really get to from the start
    def setStart(self, start):

        self.reachable = {
            stance.name: self.findReachable(stance, start)
            for stance in (WIDE, COMPACT)
        }

    # the usual start, one about halfway into the cave and one at the far end
    # each one is on open ground, because the rover is set down there
    def getStarts(self, room=2.6):

        safe = self.ground["wide"] == SAFE
        space = FreeSpace(self.ground["wide"], WIDE, self.settings)
        home = space.findStart(*self.map.toCell(0.0, 0.0), 2, 3)
        steps = space.getSteps(home)
        starts = [(0.0, 0.0, math.pi / 2)]

        reach = round(room / self.map.cell)
        open = safe.copy()

        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                if math.hypot(i, j) <= reach:
                    open &= shift(safe, i, j, False)

        cells = np.argwhere(open & (steps >= 0))
        away = steps[tuple(cells.T)]

        for share in (0.5, 1.0):

            # closest place where the rover really fits in every direction
            for number in np.argsort(np.abs(away - share * away.max())):

                x, y = self.map.toWorld(*cells[number].tolist())

                if self.isFitting(float(x), float(y)):
                    starts.append((float(x), float(y), math.pi / 2))
                    break

        return starts

    def isFitting(self, x, y):

        try:
            for number in range(8):
                Rover(self.world, self.settings, x, y, number * math.pi / 4)

        except RuntimeError:
            return False

        return True

    # true floor and ceiling from nine spots in every cell
    def measureHeights(self):

        rows, columns = self.map.shape[:2]
        cell = self.map.cell
        floors = np.full((rows, columns, 9), np.nan)
        ceilings = np.full((rows, columns, 9), np.nan)

        # skip cells with no triangle near them
        corners = self.world.triangles
        low = ((corners.min(axis=1) - self.map.origin) / cell).astype(int)
        high = ((corners.max(axis=1) - self.map.origin) / cell).astype(int)
        used = np.zeros((rows, columns), bool)

        for (i0, j0, _), (i1, j1, _) in zip(low.tolist(), high.tolist()):
            used[i0:i1 + 1, j0:j1 + 1] = True

        for i, j in np.argwhere(used).tolist():

            x, y = self.map.toWorld(i, j)

            for number in range(9):

                floors[i, j, number], ceilings[i, j, number] = (
                    self.world.getFloorAndCeiling(
                        x + (number // 3 - 1) * cell / 3,
                        y + (number % 3 - 1) * cell / 3
                    )
                )

        # cells with most spots outside the cave do not count
        seen = np.isfinite(floors).sum(axis=2) >= 5
        floors[~seen] = 0
        ceilings[~seen] = 0

        self.floor = np.where(seen, np.nanmean(floors, axis=2), np.nan)
        self.headroom = np.where(
            seen,
            np.nanmin(ceilings - floors, axis=2),
            np.inf
        )

    def classify(self, stance):

        return classifyGround(
            self.floor,
            self.headroom,
            np.zeros_like(self.floor),
            stance.height,
            self.settings
        )

    # ground that some part of the rover can cover
    def findReachable(self, stance, start):

        space = FreeSpace(self.ground[stance.name], stance, self.settings)
        pose = space.findStart(*self.map.toCell(*start), 2, 3)

        if pose is None:
            return np.zeros(space.shape, bool)

        return space.getSteps(pose) >= 0

    # fill a voxel for every bit of true surface
    def createVoxels(self):

        a, b, c = np.moveaxis(self.world.triangles, 1, 0)
        longest = np.maximum(
            np.linalg.norm(b - a, axis=1),
            np.linalg.norm(c - a, axis=1)
        )
        voxels = []

        # big triangles get more points so no voxel between them is skipped
        parts = np.ceil(longest / 0.12).astype(int)

        for count in np.unique(parts):

            group = parts == count
            u, v = np.meshgrid(
                np.linspace(0, 1, count + 1),
                np.linspace(0, 1, count + 1)
            )
            inside = u + v <= 1.0001
            u, v = u[inside][:, None, None], v[inside][:, None, None]

            for rows in np.array_split(
                np.flatnonzero(group),
                max(1, group.sum() * len(u) // 2000000)
            ):
                points = (
                    a[rows] + (b - a)[rows] * u + (c - a)[rows] * v
                ).reshape(-1, 3)
                voxels.append(np.unique(self.map.toVoxels(points)[0]))

        self.voxels = np.zeros(self.map.shape, bool)
        self.voxels.ravel()[np.unique(np.concatenate(voxels))] = True

        # one voxel of space around the surface, for measurement noise
        self.nearVoxels = grow(self.voxels)

    # compare the map of a finished run with the true cave
    def score(self, navigator):

        result = {}

        # how much of the reachable ground was mapped
        reachable = self.reachable["wide"]

        if self.settings.canChangeStance:
            reachable = reachable | self.reachable["compact"]

        ground = navigator.map.getGround(COMPACT)
        known = ground != UNKNOWN
        result["mapped"] = float(known[reachable].mean())

        # ground safety, using the normal wide stance
        ground = navigator.map.getGround(WIDE)
        truth = self.ground["wide"]
        both = (ground != UNKNOWN) & (truth != UNKNOWN)
        found = (ground == HAZARD) & both
        real = (truth == HAZARD) & both

        # a hazard one cell away counts, because edges fall between cells
        result["hazardRecall"] = getShare(real & grow(found), real)
        result["hazardPrecision"] = getShare(found & grow(real), found)

        # strict score without any tolerance, shared cells / all cells
        result["hazardIoU"] = getShare(real & found, real | found)

        # 3D surface
        seen = (navigator.map.logOdds > 0) & (navigator.map.hits > 0)
        result["voxelPrecision"] = getShare(seen & self.nearVoxels, seen)

        # only surface beside ground that could be reached
        near = reachable

        for _ in range(round(4 / self.map.cell)):
            near = grow(near)

        wanted = self.voxels & near[:, :, None]
        result["voxelRecall"] = getShare(wanted & grow(seen), wanted)
        result["voxelIoU"] = getShare(
            wanted & seen,
            wanted | (seen & near[:, :, None])
        )

        result["hazards"] = self.scoreHazards(ground)

        return result

    # check every planted hazard by itself
    def scoreHazards(self, ground):

        if self.world.caveName == "lunar_tube":
            return []

        scores = []

        # a mark one cell away still stops the rover in time
        marked = grow(ground == HAZARD)
        rows, columns = np.indices(ground.shape)
        x, y = self.map.toWorld(rows, columns)

        for hazard in CAVES[self.world.caveName].get("hazards", []):

            inside = (
                np.hypot(x - hazard["x"], y - hazard["y"])
                < hazard["radius"] + self.map.cell
            )
            real = inside & (self.ground["wide"] == HAZARD)
            seen = real & (ground != UNKNOWN)

            scores.append({
                "kind": hazard["kind"],
                "x": hazard["x"],
                "y": hazard["y"],
                "seen": getShare(seen, real),
                "found": getShare(real & marked, real),

                # the dangerous mistake, hazard cells believed to be safe
                "missed": getShare(
                    real & (ground == SAFE) & ~marked,
                    real
                )
            })

        return scores


def getShare(part, whole):

    total = whole.sum()

    return float(part.sum() / total) if total else math.nan


# make a filled area one cell bigger in every direction
def grow(filled):

    result = filled.copy()

    for axis in range(filled.ndim):

        ahead = [slice(None)] * filled.ndim
        behind = [slice(None)] * filled.ndim
        ahead[axis] = slice(1, None)
        behind[axis] = slice(None, -1)

        wider = result.copy()
        wider[tuple(ahead)] |= result[tuple(behind)]
        wider[tuple(behind)] |= result[tuple(ahead)]
        result = wider

    return result
