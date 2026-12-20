import heapq
import math


class FrontierPlanner:

    def __init__(self, settings):

        self.visited = []
        self.failed = []

        # large frontiers with no safe way to get there
        self.unreachable = 0

        # only block frontiers very close to old targets, in meters
        self.visitedRadius = 1.0
        self.failedRadius = 1.0

        # how far from a frontier the rover may stop to look at it, in meters
        self.viewDistance = settings.getPlanningRadius() + 2

        # starting location is saved the first time a target is chosen
        self.startX = None
        self.startY = None

    # choose the best frontier that has not been completed
    # start is the grid cell the rover thinks it is in
    def chooseFrontier(self, start, frontiers, gridMap, safeCells):

        if self.startX is None:
            self.startX, self.startY = start

        distances = self.getPathDistances(start, safeCells)

        best = None
        bestScore = float("inf")
        self.unreachable = 0

        for frontier in frontiers:

            if self.wasVisited(frontier, gridMap):
                continue

            if self.wasFailed(frontier, gridMap):
                continue

            frontier.goal = self.findGoal(frontier, distances, gridMap)

            if frontier.goal is None:
                self.unreachable += 1
                continue

            frontier.distance = distances[frontier.goal] * gridMap.cellSize

            score = self.getScore(frontier, gridMap)

            if score < bestScore:
                bestScore = score
                best = frontier

        return best

    # lower is better, all parts are in meters
    # prefer nearby large frontiers while still encouraging deeper exploration
    def getScore(self, frontier, gridMap):

        return (
            frontier.distance
            - frontier.size * gridMap.cellSize * 0.75
            - self.getStartDistance(frontier, gridMap) * 0.3
        )

    def getStartDistance(self, frontier, gridMap):

        return gridMap.cellSize * math.hypot(
            frontier.x - self.startX,
            frontier.y - self.startY
        )

    # driving distance in cells from the rover to every safe cell
    def getPathDistances(self, start, safeCells):

        distances = {start: 0.0}
        openList = [(0.0, start)]

        while openList:

            cost, (x, y) = heapq.heappop(openList)

            if cost > distances[(x, y)]:
                continue

            for offsetX in (-1, 0, 1):

                for offsetY in (-1, 0, 1):

                    cell = (x + offsetX, y + offsetY)

                    if cell not in safeCells:
                        continue

                    # do not cut corners, same rule as A*
                    if (
                        (x + offsetX, y) not in safeCells
                        or (x, y + offsetY) not in safeCells
                    ):
                        continue

                    newCost = cost + math.hypot(offsetX, offsetY)

                    if newCost < distances.get(cell, float("inf")):
                        distances[cell] = newCost
                        heapq.heappush(openList, (newCost, cell))

        return distances

    # closest reachable place to look at the frontier from
    # the rover cannot stand on it, because the cells behind it are unknown
    def findGoal(self, frontier, distances, gridMap):

        bestGap = self.viewDistance / gridMap.cellSize
        reach = math.ceil(bestGap)
        best = None

        for x in range(frontier.x - reach, frontier.x + reach + 1):

            for y in range(frontier.y - reach, frontier.y + reach + 1):

                if (x, y) not in distances:
                    continue

                gap = math.hypot(x - frontier.x, y - frontier.y)

                if gap < bestGap:
                    best = (x, y)
                    bestGap = gap

        return best

    def isNear(self, frontier, places, radius, gridMap):

        x, y = gridMap.gridToWorld(frontier.x, frontier.y)

        return any(
            math.hypot(x - oldX, y - oldY) < radius
            for oldX, oldY in places
        )

    def wasVisited(self, frontier, gridMap):

        return self.isNear(
            frontier,
            self.visited,
            self.visitedRadius,
            gridMap
        )

    def wasFailed(self, frontier, gridMap):

        return self.isNear(
            frontier,
            self.failed,
            self.failedRadius,
            gridMap
        )

    # remember a completed frontier
    def addVisited(self, frontier, gridMap):

        self.visited.append(
            gridMap.gridToWorld(frontier.x, frontier.y)
        )

    # remember a target that could not be reached
    def addFailed(self, frontier, gridMap):

        self.failed.append(
            gridMap.gridToWorld(frontier.x, frontier.y)
        )


# common baseline, always drive to the closest frontier (Yamauchi, 1997)
class NearestFrontierPlanner(FrontierPlanner):

    def getScore(self, frontier, gridMap):

        return frontier.distance
