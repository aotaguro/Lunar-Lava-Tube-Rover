import heapq
import math

import numpy as np

from sim.mapping import SAFE, shift
from sim.rover import wrap


# grid moves in order of heading, each one is 45 degrees further left
DIRECTIONS = [
    (1, 0), (1, 1), (0, 1), (-1, 1),
    (-1, 0), (-1, -1), (0, -1), (1, -1)
]


# cells covered by the rover at one heading, compared to its center cell
# offset is where the rover stands inside that cell
def getCoveredCells(stance, heading, cell, gap, offset):

    halfLength = stance.length / 2 + gap
    halfWidth = stance.width / 2 + gap
    cosine, sine = abs(math.cos(heading)), abs(math.sin(heading))
    reach = math.ceil((halfLength + halfWidth) / cell) + 1

    cells = []

    for i in range(-reach, reach + 1):

        for j in range(-reach, reach + 1):

            x, y = i * cell - offset[0], j * cell - offset[1]

            # two boxes overlap when no side direction separates them
            along = abs(x * math.cos(heading) + y * math.sin(heading))
            across = abs(y * math.cos(heading) - x * math.sin(heading))
            size = cell / 2 * (cosine + sine)

            if (
                along < halfLength + size
                and across < halfWidth + size
                and abs(x) < halfLength * cosine + halfWidth * sine + cell / 2
                and abs(y) < halfLength * sine + halfWidth * cosine + cell / 2
            ):
                cells.append((i, j))

    return cells


# where the rover center can be, for every heading
class FreeSpace:

    # every position is shifted by the offset, so the first one is exactly
    # where the rover is now and not just the middle of its cell
    def __init__(self, ground, stance, settings, offset=(0.0, 0.0)):

        self.shape = ground.shape
        self.offset = offset
        self.cell = settings.cellSize

        blocked = ground != SAFE

        # 8 headings cover half a circle, the other half looks the same
        self.free = []

        for number in range(8):

            covered = np.zeros_like(blocked)

            for i, j in getCoveredCells(
                stance,
                number * math.pi / 8,
                self.cell,
                settings.clearance,
                offset
            ):
                covered |= shift(blocked, i, j, True)

            self.free.append(~covered)

        # bytes are much faster to read one at a time than arrays
        self.bytes = [free.tobytes() for free in self.free]
        self.any = np.logical_or.reduce(self.free[::2])

    # heading is 0 to 7 in steps of 45 degrees
    def isFree(self, i, j, heading):

        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
            return False

        return self.bytes[heading * 2 % 8][i * self.shape[1] + j] != 0

    # number of moves from the start to every cell, -1 if it cannot be reached
    # uses the same moves as A*, so a reachable cell always has a path
    def getSteps(self, start):

        # only look at the part of the map that has any free cells
        rows = np.flatnonzero(self.any.any(axis=1))
        columns = np.flatnonzero(self.any.any(axis=0))
        steps = np.full(self.shape, -1, np.int32)

        if len(rows) == 0:
            return steps

        area = (
            slice(rows[0], rows[-1] + 1),
            slice(columns[0], columns[-1] + 1)
        )

        # cells left to visit for every heading
        left = np.array([self.free[k * 2 % 8][area] for k in range(8)])

        # the spot also has to be free halfway through a turn
        turns = np.array([self.free[(k * 2 + 1) % 8][area] for k in range(8)])

        found = np.full(left.shape[1:], -1, np.int32)
        edge = np.zeros_like(left)
        edge[start[2], start[0] - rows[0], start[1] - columns[0]] = True
        count = 0

        while edge.any():

            left &= ~edge
            found[edge.any(axis=0) & (found < 0)] = count
            count += 1

            turned = edge & turns
            wider = np.roll(turned, 1, axis=0)
            wider |= np.roll(edge, -1, axis=0) & turns

            for heading, (i, j) in enumerate(DIRECTIONS):
                wider[heading] |= shift(edge[heading], i, j, False)
                wider[heading] |= shift(edge[heading], -i, -j, False)

            edge = wider & left

        steps[area] = found

        return steps

    # closest pose that is free, used when the rover stands too near a wall
    def findStart(self, i, j, heading, reach):

        best = None

        for di in range(-reach, reach + 1):

            for dj in range(-reach, reach + 1):

                for turn in range(-2, 3):

                    pose = (i + di, j + dj, (heading + turn) % 8)
                    cost = math.hypot(di, dj) + abs(turn)

                    if (best is None or cost < best[0]) and self.isFree(*pose):
                        best = (cost, pose)

        return best[1] if best else None


# A* search over position and heading
# returns a list of (i, j, heading, driving backward)
def findPath(space, start, goal):

    rows, columns = space.shape
    goalI, goalJ = goal

    # estimate remaining path distance
    def getEstimate(i, j):

        di, dj = abs(i - goalI), abs(j - goalJ)

        return max(di, dj) + (math.sqrt(2) - 1) * min(di, dj)

    free = space.bytes
    bestCost = {start: 0.0}
    cameFrom = {}
    openList = [(getEstimate(start[0], start[1]), 0.0, start)]

    # turning 45 degrees takes as long as driving one meter
    turnCost = 1 / space.cell

    while openList:

        _, cost, pose = heapq.heappop(openList)

        if cost > bestCost[pose]:
            continue

        i, j, heading = pose

        if i == goalI and j == goalJ:
            return buildPath(cameFrom, pose)

        moves = []
        di, dj = DIRECTIONS[heading]
        length = math.hypot(di, dj)
        same = free[heading * 2 % 8]

        # backward is allowed for leaving dead ends, but costs more
        for sign, price in ((1, length), (-1, length * 1.4)):

            a, b = i + sign * di, j + sign * dj

            if (
                0 <= a < rows and 0 <= b < columns
                and same[a * columns + b]
            ):
                moves.append((price, (a, b, heading), sign < 0))

        # turning on the spot also has to be free halfway through the turn
        place = i * columns + j

        for turn in (1, -1):

            new = (heading + turn) % 8

            if (
                free[(heading * 2 + turn) % 8][place]
                and free[new * 2 % 8][place]
            ):
                moves.append((turnCost, (i, j, new), False))

        for price, new, backward in moves:

            newCost = cost + price

            if newCost < bestCost.get(new, math.inf):

                bestCost[new] = newCost
                cameFrom[new] = (pose, backward)

                heapq.heappush(openList, (
                    newCost + getEstimate(new[0], new[1]),
                    newCost,
                    new
                ))

    return []


def buildPath(cameFrom, pose):

    path = []

    while pose in cameFrom:

        previous, backward = cameFrom[pose]
        path.append((*pose, backward))
        pose = previous

    path.append((*pose, False))
    path.reverse()

    return path


class Frontier:

    def __init__(self, i, j, size):

        self.i = i
        self.j = j
        self.size = size

        # cell the rover drives to in order to see this frontier
        self.goal = None
        self.distance = 0.0


# find groups of cells at the edge of the known ground
# a long edge is split into pieces, so each part of it gets its own visit
def findFrontiers(edges, smallest, longest):

    left = set(zip(*(axis.tolist() for axis in np.nonzero(edges))))

    frontiers = []

    # sorted so the same seed always gives the same run
    for first in sorted(left):

        if first not in left:
            continue

        left.discard(first)
        cluster = [first]

        # collect connected frontier cells
        for i, j in cluster:

            for di, dj in DIRECTIONS:

                cell = (i + di, j + dj)

                if cell in left and math.hypot(
                    cell[0] - first[0],
                    cell[1] - first[1]
                ) <= longest:
                    left.discard(cell)
                    cluster.append(cell)

        # an opening smaller than the rover cannot be a passage
        if len(cluster) < smallest:
            continue

        # choose a real cell closest to the middle of the group
        middleI = sum(cell[0] for cell in cluster) / len(cluster)
        middleJ = sum(cell[1] for cell in cluster) / len(cluster)

        i, j = min(cluster, key=lambda cell: (
            (cell[0] - middleI) ** 2 + (cell[1] - middleJ) ** 2
        ))

        frontiers.append(Frontier(i, j, len(cluster)))

    return frontiers


# decides which frontier to explore next
class FrontierPlanner:

    # how far from a frontier the rover may stop to look at it, in meters
    VIEW_DISTANCE = 4.0

    # if nothing is that close, drive as near as possible to one this far away
    # the ground beside walls is often only seen from close by
    FAR_DISTANCE = 8.0

    def __init__(self, settings):

        self.rule = settings.frontierRule
        self.cell = settings.cellSize

        # frontiers that are finished or were blocked, and the spot they were
        # looked at from, as x, y, goal x, goal y in meters
        self.done = []

        # large frontiers with no safe way to get there
        self.unreachable = 0

        self.startCell = None

    # lower is better, all parts are in meters
    def getScore(self, frontier):

        fromStart = self.cell * math.hypot(
            frontier.i - self.startCell[0],
            frontier.j - self.startCell[1]
        )
        size = frontier.size * self.cell

        # common baseline, always drive to the closest one (Yamauchi, 1997)
        if self.rule == "nearest":
            return frontier.distance

        if self.rule == "deepest":
            return frontier.distance * 0.2 - fromStart - size * 0.5

        # prefer nearby large frontiers while still encouraging depth
        return frontier.distance - size * 0.75 - fromStart * 0.3

    # frontiers that can be reached, best one first
    def rank(self, frontiers, steps, voxelMap, viewDistance=VIEW_DISTANCE):

        self.unreachable = 0
        reachable = np.argwhere(steps >= 0)
        choices = []

        for frontier in frontiers:

            gaps = np.hypot(
                reachable[:, 0] - frontier.i,
                reachable[:, 1] - frontier.j
            ) * self.cell

            closest = int(np.argmin(gaps)) if len(gaps) else -1

            if closest < 0 or gaps[closest] > viewDistance:
                self.unreachable += 1
                continue

            frontier.goal = tuple(reachable[closest].tolist())

            if self.isDone(frontier, voxelMap):
                continue

            frontier.distance = float(steps[frontier.goal]) * self.cell
            choices.append(frontier)

        return sorted(choices, key=self.getScore)

    def isDone(self, frontier, voxelMap):

        x, y = voxelMap.toWorld(frontier.i, frontier.j)

        goalX, goalY = voxelMap.toWorld(*frontier.goal)

        # looking at it from a new spot can still show something new
        return any(
            math.hypot(x - oldX, y - oldY) < 1.2
            and math.hypot(goalX - oldGoalX, goalY - oldGoalY) < 0.8
            for oldX, oldY, oldGoalX, oldGoalY in self.done
        )

    # remember a frontier that was looked at or could not be reached
    def addDone(self, frontier, voxelMap):

        self.done.append((
            *voxelMap.toWorld(frontier.i, frontier.j),
            *voxelMap.toWorld(*frontier.goal)
        ))


# turns a path into drive and turn commands
class PathFollower:

    def __init__(self, settings):

        self.settings = settings
        self.waypoints = []
        self.blocked = False

        # lowered when wheel slip is noticed
        self.speedScale = 1.0

        # steps where the rover moved while its map said it was not clear
        self.recoveryMoves = 0

    # keep only the corners of the path, as x, y, heading, backward, turning
    def setPath(self, path, voxelMap, offset):

        self.waypoints = []
        self.blocked = False

        for k in range(len(path)):

            i, j, heading, backward = path[k]
            x, y = voxelMap.toWorld(i, j)
            turning = k == 0 or path[k][:2] == path[k - 1][:2]

            point = (
                x + offset[0],
                y + offset[1],
                heading,
                backward,
                turning
            )

            # the same heading and direction makes one straight line
            if (
                self.waypoints
                and not turning
                and self.waypoints[-1][2:] == point[2:]
            ):
                self.waypoints[-1] = point
            else:
                self.waypoints.append(point)

    def clearPath(self):

        self.waypoints = []
        self.blocked = False

    def isFinished(self):

        return not self.waypoints

    # work out how far to drive and turn during this step
    # only the estimated pose and the rover's own map are used
    def getCommand(
        self, x, y, yaw, stance, ground, voxelMap, limit, dt
    ):

        if self.isFinished():
            return 0.0, 0.0

        # turns are followed one by one, because the other way around
        # could hit something
        while self.waypoints[0][4]:

            angle = wrap(self.waypoints[0][2] * math.pi / 4 - yaw)

            if abs(angle) > math.radians(3):

                turn = max(-limit, min(limit, angle))

                if self.isMoveSafe(
                    x, y, yaw, 0.0, turn, stance, ground, voxelMap
                ):
                    return 0.0, turn

                self.blocked = True
                return 0.0, 0.0

            self.waypoints.pop(0)

            if self.isFinished():
                return 0.0, 0.0

        targetX, targetY, _, backward, _ = self.waypoints[0]
        distance = math.hypot(targetX - x, targetY - y)

        if distance < 0.12:
            self.waypoints.pop(0)
            return 0.0, 0.0

        angle = math.atan2(targetY - y, targetX - x) - yaw
        angle = wrap(angle + math.pi if backward else angle)

        turn = max(-limit, min(limit, angle))
        movement = 0.0

        # turn on the spot first when facing the wrong way
        if abs(angle) < math.radians(6):

            movement = min(
                self.settings.speed * self.speedScale * dt,
                distance
            ) * (-1 if backward else 1)

        if not self.isMoveSafe(
            x, y, yaw, movement, turn, stance, ground, voxelMap
        ):
            self.blocked = True
            return 0.0, 0.0

        return movement, turn

    # every cell under the rover must be observed safe before it moves there
    def isMoveSafe(
        self, x, y, yaw, movement, turn, stance, ground, voxelMap
    ):

        unsafe = countUnsafe(
            x + math.cos(yaw + turn / 2) * movement,
            y + math.sin(yaw + turn / 2) * movement,
            yaw + turn,
            stance,
            ground,
            voxelMap
        )

        if unsafe == 0:
            return True

        # if the map changed and the rover is already on unsafe cells,
        # it may only make moves that do not cover more of them
        if unsafe <= countUnsafe(x, y, yaw, stance, ground, voxelMap):
            self.recoveryMoves += 1
            return True

        return False


# count cells under the rover that were not seen to be safe
def countUnsafe(x, y, yaw, stance, ground, voxelMap):

    cell = voxelMap.cell
    length, width = stance.length, stance.width
    forward, side = np.meshgrid(
        np.linspace(
            -length / 2,
            length / 2,
            math.ceil(length / cell * 2) + 1
        ),
        np.linspace(
            -width / 2,
            width / 2,
            math.ceil(width / cell * 2) + 1
        )
    )

    cosine, sine = math.cos(yaw), math.sin(yaw)

    i = ((
        x + cosine * forward - sine * side - voxelMap.origin[0]
    ) // cell).astype(int).ravel()
    j = ((
        y + sine * forward + cosine * side - voxelMap.origin[1]
    ) // cell).astype(int).ravel()

    inside = (
        (i >= 0) & (j >= 0) & (i < ground.shape[0]) & (j < ground.shape[1])
    )

    bad = ~inside
    bad[inside] = ground[i[inside], j[inside]] != SAFE

    # count each cell once
    return len(set(zip(i[bad].tolist(), j[bad].tolist())))


# true if every small step of a move covers no more unsafe cells than the last
# returns the pose at the end, or None if something is in the way
def followMove(x, y, yaw, turn, distance, stance, ground, voxelMap):

    steps = max(1, math.ceil(max(abs(turn) / 0.04, abs(distance) / 0.1)))
    last = countUnsafe(x, y, yaw, stance, ground, voxelMap)

    for _ in range(steps):

        yaw += turn / steps
        x += math.cos(yaw) * distance / steps
        y += math.sin(yaw) * distance / steps

        unsafe = countUnsafe(x, y, yaw, stance, ground, voxelMap)

        if unsafe > last:
            return None

        last = unsafe

    return x, y, yaw


# every cell under the rover and its safety gap is safe at this heading
def hasRoom(x, y, heading, stance, ground, voxelMap, gap):

    i, j = voxelMap.toCell(x, y)
    middle = voxelMap.toWorld(i, j)
    offset = x - middle[0], y - middle[1]

    for di, dj in getCoveredCells(
        stance,
        heading * math.pi / 4,
        voxelMap.cell,
        gap,
        offset
    ):

        a, b = i + di, j + dj

        if not (
            0 <= a < ground.shape[0] and 0 <= b < ground.shape[1]
            and ground[a, b] == SAFE
        ):
            return False

    return True


# paths start at a multiple of 45 degrees, but the rover can stand at any angle
# find the closest of those headings that it can really turn to from here
def findStartHeading(x, y, yaw, stance, ground, voxelMap, gap):

    turns = sorted(
        (wrap(heading * math.pi / 4 - yaw) for heading in range(8)),
        key=abs
    )

    for turn in turns[:5]:

        heading = round((yaw + turn) / (math.pi / 4)) % 8

        if hasRoom(
            x, y, heading, stance, ground, voxelMap, gap
        ) and followMove(
            x, y, yaw, turn, 0.0, stance, ground, voxelMap
        ) is not None:
            return heading

    return None


# shortest way from a tight spot to a pose where a path can start
# uses much smaller moves than A*, so it only searches close to the rover
# isGoal can ask for more than that, it gets the pose and its start heading
# returns a list of (turn, distance) moves, or nothing if there is no way
def findEscape(x, y, yaw, stance, ground, voxelMap, gap, isGoal=None):

    MOVES = [
        (0.0, 0.25), (0.0, -0.25),
        (math.pi / 16, 0.0), (-math.pi / 16, 0.0)
    ]

    openList = [(0.0, 0, (x, y, yaw), [])]
    visited = set()
    count = 0

    while openList and len(visited) < 1500:

        cost, _, pose, moves = heapq.heappop(openList)

        key = (
            round((pose[0] - x) / 0.2),
            round((pose[1] - y) / 0.2),
            round(wrap(pose[2] - yaw) / (math.pi / 16)) % 32
        )

        if key in visited:
            continue

        visited.add(key)

        heading = findStartHeading(*pose, stance, ground, voxelMap, gap)

        if moves and heading is not None and (
            isGoal is None or isGoal(pose, heading)
        ):
            return moves

        for turn, distance in MOVES:

            end = followMove(
                *pose, turn, distance, stance, ground, voxelMap
            )

            if end is None or math.hypot(end[0] - x, end[1] - y) > 3:
                continue

            count += 1
            heapq.heappush(openList, (
                cost + abs(turn) + abs(distance),
                count,
                end,
                moves + [(turn, distance)]
            ))

    return []
