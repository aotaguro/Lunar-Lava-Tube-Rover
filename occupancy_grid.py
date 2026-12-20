import math


class OccupancyGrid:

    # bounds are (smallest x, smallest y, largest x, largest y) in meters
    def __init__(self, bounds, cellSize):

        self.cellSize = cellSize

        # grid position of world position (0, 0)
        self.originX = math.ceil(-bounds[0] / cellSize)
        self.originY = math.ceil(-bounds[1] / cellSize)

        self.width = self.originX + math.ceil(bounds[2] / cellSize) + 1
        self.height = self.originY + math.ceil(bounds[3] / cellSize) + 1

        # -1 = unknown
        # 0 = free
        # 1 = obstacle
        self.grid = [
            [-1 for _ in range(self.width)]
            for _ in range(self.height)
        ]

        # log-odds of every seen cell being a wall
        # this lets later scans fix a wrong cell instead of keeping it forever
        self.logOdds = {}
        self.hitStep = 0.9
        self.missStep = -0.4
        self.lowest = -2.0
        self.highest = 3.5

        self.freeCells = set()

        # cells changed since the map was last drawn
        self.changedCells = set()

    # convert world position into grid position
    def worldToGrid(self, x, y):

        gridX = round(x / self.cellSize) + self.originX
        gridY = round(y / self.cellSize) + self.originY

        return gridX, gridY

    # convert grid position into world position
    def gridToWorld(self, x, y):

        worldX = (x - self.originX) * self.cellSize
        worldY = (y - self.originY) * self.cellSize

        return worldX, worldY

    # update map using wall points placed from the estimated pose
    # openPoints are the ends of beams that passed through open space
    def update(self, pose, points, openPoints=()):

        startGX, startGY = self.worldToGrid(pose[0], pose[1])

        hitCells = set()
        missCells = set()

        for point in points:

            endGX, endGY = self.worldToGrid(point.x, point.y)

            missCells.update(
                self.getLine(startGX, startGY, endGX, endGY)[:-1]
            )

            hitCells.add((endGX, endGY))

        for x, y in openPoints:

            missCells.update(
                self.getLine(startGX, startGY, *self.worldToGrid(x, y))
            )

        # a cell hit by any beam in this scan is not also counted as free
        for cell in missCells - hitCells:
            self.addEvidence(cell, self.missStep)

        for cell in hitCells:
            self.addEvidence(cell, self.hitStep)

    # change how sure the map is about one cell
    def addEvidence(self, cell, step):

        x, y = cell

        if not self.isInside(x, y):
            return

        value = self.logOdds.get(cell, 0.0) + step
        value = max(self.lowest, min(self.highest, value))
        self.logOdds[cell] = value

        state = 1 if value > 0 else 0

        if self.grid[y][x] == state:
            return

        self.grid[y][x] = state
        self.changedCells.add(cell)

        if state == 0:
            self.freeCells.add(cell)
        else:
            self.freeCells.discard(cell)

    # create cells between two grid positions
    def getLine(self, x0, y0, x1, y1):

        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        error = dx - dy

        while True:

            cells.append((x0, y0))

            if x0 == x1 and y0 == y1:
                break

            error2 = 2 * error

            if error2 > -dy:
                error -= dy
                x0 += sx

            if error2 < dx:
                error += dx
                y0 += sy

        return cells

    def isInside(self, x, y):

        return (
            0 <= x < self.width and
            0 <= y < self.height
        )

    # every cell touched by a circle around a world position
    def getFootprint(self, x, y, radius):

        half = self.cellSize / 2
        centerX, centerY = self.worldToGrid(x, y)
        reach = math.ceil(radius / self.cellSize) + 1

        cells = []

        for gridY in range(centerY - reach, centerY + reach + 1):

            for gridX in range(centerX - reach, centerX + reach + 1):

                cellX, cellY = self.gridToWorld(gridX, gridY)

                # distance from the circle center to the closest part of the cell
                gapX = max(abs(cellX - x) - half, 0)
                gapY = max(abs(cellY - y) - half, 0)

                if math.hypot(gapX, gapY) < radius:
                    cells.append((gridX, gridY))

        return cells

    # count cells under the rover that were not observed to be free
    def countUnsafeCells(self, x, y, radius):

        return sum(
            1 for cell in self.getFootprint(x, y, radius)
            if cell not in self.freeCells
        )

    # cells where the rover center can be without covering any cell
    # that is a wall or has not been seen yet
    def getSafeCells(self, radius):

        reach = math.ceil(radius / self.cellSize)

        offsets = [
            (x, y)
            for x in range(-reach, reach + 1)
            for y in range(-reach, reach + 1)
            if math.hypot(x, y) * self.cellSize < radius
        ]

        # only non-free cells that touch free space need to be checked
        border = {
            (x + offsetX, y + offsetY)
            for x, y in self.freeCells
            for offsetX in (-1, 0, 1)
            for offsetY in (-1, 0, 1)
        } - self.freeCells

        unsafe = {
            (x + offsetX, y + offsetY)
            for x, y in border
            for offsetX, offsetY in offsets
        }

        return self.freeCells - unsafe

    def getGrid(self):

        return self.grid
