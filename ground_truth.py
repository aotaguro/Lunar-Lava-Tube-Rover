import math
from collections import deque

from occupancy_grid import OccupancyGrid


# true map of the cave, only used to pick start points and score results
class GroundTruth:

    def __init__(self, world, settings, start=(0, 0)):

        self.gridMap = OccupancyGrid(world.getBounds(), settings.cellSize)

        walls = self.getWallCells(world.wallSegments)
        self.free = self.floodFill(start, walls)

        # only count walls that can be seen from inside the cave
        self.walls = {
            cell for cell in walls
            if any(
                neighbor in self.free
                for neighbor in self.getNeighbors(cell)
            )
        }

        # places where the rover body really fits, with no planning gap added
        self.gridMap.freeCells = self.free

        fits = self.gridMap.getSafeCells(
            settings.getBodyRadius() + settings.cellSize / 2
        )

        self.centers = self.getDistances(start, fits)

        # all floor the rover could cover while driving
        self.reachable = self.free & {
            cell
            for x, y in self.centers
            for cell in self.gridMap.getFootprint(
                *self.gridMap.gridToWorld(x, y),
                settings.getBodyRadius()
            )
        }

    # mark every cell crossed by a wall line
    def getWallCells(self, segments):

        cells = set()
        step = self.gridMap.cellSize / 10

        for (x0, y0), (x1, y1) in segments:

            count = math.ceil(math.hypot(x1 - x0, y1 - y0) / step) + 1

            for i in range(count + 1):

                cells.add(self.gridMap.worldToGrid(
                    x0 + (x1 - x0) * i / count,
                    y0 + (y1 - y0) * i / count
                ))

        return cells

    def getNeighbors(self, cell):

        x, y = cell

        return [
            (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1),
            (x + 1, y + 1), (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1)
        ]

    # all open cells connected to the start
    def floodFill(self, start, walls):

        first = self.gridMap.worldToGrid(*start)
        found = {first}
        queue = deque([first])

        while queue:

            for neighbor in self.getNeighbors(queue.popleft())[:4]:

                if neighbor in found or neighbor in walls:
                    continue

                if not self.gridMap.isInside(*neighbor):
                    raise RuntimeError("The cave has an opening in its wall")

                found.add(neighbor)
                queue.append(neighbor)

        return found

    # steps from the start to every place the rover fits
    def getDistances(self, start, fits):

        first = self.gridMap.worldToGrid(*start)

        if first not in fits:
            raise RuntimeError("The rover does not fit at the start point")

        distances = {first: 0}
        queue = deque([first])

        while queue:

            cell = queue.popleft()

            for neighbor in self.getNeighbors(cell):

                if neighbor in fits and neighbor not in distances:
                    distances[neighbor] = distances[cell] + 1
                    queue.append(neighbor)

        return distances

    # start 0 is the cave entrance, 1 is halfway in and 2 is the far end
    def getStartPoint(self, number, settings):

        if number == 0:
            return 0.0, 0.0

        # only places the planner can drive to and leave again
        roomy = self.getDistances(
            (0, 0),
            self.gridMap.getSafeCells(
                settings.getPlanningRadius() + settings.cellSize
            )
        )

        ordered = sorted(
            (distance, cell)
            for cell, distance in roomy.items()
        )

        index = len(ordered) // 2 if number == 1 else len(ordered) - 1

        return self.gridMap.gridToWorld(*ordered[index][1])
