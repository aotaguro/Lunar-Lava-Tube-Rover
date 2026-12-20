import math

from astar import AStar
from frontier import FrontierDetector
from frontier_planner import FrontierPlanner, NearestFrontierPlanner
from occupancy_grid import OccupancyGrid
from path_follower import PathFollower
from pointcloud import PointCloud
from visual_frontier_planner import VisualFrontierPlanner


PLANNERS = {
    "depth": FrontierPlanner,
    "deepest": VisualFrontierPlanner,
    "nearest": NearestFrontierPlanner
}


# everything the rover works out by itself
# it only gets odometry and range readings, never the true pose or cave
class Navigator:

    def __init__(self, settings, sensor, estimator, bounds, backupSensor=None):

        self.settings = settings
        self.sensor = sensor
        self.backupSensor = backupSensor
        self.estimator = estimator

        self.pointCloud = PointCloud()
        self.map = OccupancyGrid(bounds, settings.cellSize)
        self.detector = FrontierDetector(
            minimumSize=max(2, round(settings.bodyWidth / settings.cellSize))
        )
        self.gapDetector = FrontierDetector(minimumSize=1)
        self.planner = PLANNERS[settings.frontierRule](settings)
        self.astar = AStar()
        self.pathFollower = PathFollower(settings)

        self.frontiers = []
        self.currentPath = []
        self.currentTarget = None

        # a sensor that cannot see behind itself starts with one full turn
        self.turnLeft = 0.0 if sensor.fieldOfView >= 360 else 2 * math.pi

        # small gaps visited in a row without opening a new passage
        self.gapVisits = 0

        self.finished = False
        self.emptyPlans = 0
        self.retriedFailed = False
        self.lookedAround = False

        # sensor lost with no backup, the rover stops where it is
        self.emptyScans = 0
        self.stopped = False

        # slip detection
        self.recentCorrection = 0.0
        self.recentDistance = 0.0
        self.slipDetected = False

        # list of (time, text) for the results
        self.events = []

    # use encoder and gyro readings to predict the new pose
    def predict(self, distance, turn):

        self.recentDistance += distance
        self.estimator.predict(distance, turn)

    # take a scan, correct the pose, then add the scan to the map
    def sense(self, time):

        scan = self.sensor.scan()

        hits = sum(1 for reading in scan if reading.hit)
        self.checkSensor(hits, len(scan), time)

        self.checkSlip(self.estimator.correct(scan), time)

        pose = self.estimator.getPose()

        self.map.update(
            pose,
            self.pointCloud.createPointCloud(scan, pose),
            self.getOpenPoints(scan, pose) if self.emptyScans == 0 else ()
        )

    # ends of beams that found no wall within range
    # a single empty beam is probably a dropout, so it only counts as open
    # space when the beams on both sides are empty too
    # the 2D rover cannot tell this apart from a hole in the floor
    def getOpenPoints(self, scan, pose):

        x, y, heading = pose
        fullCircle = self.sensor.fieldOfView >= 360
        openPoints = []

        for i, reading in enumerate(scan):

            if not fullCircle and i in (0, len(scan) - 1):
                continue

            if (
                reading.hit
                or scan[i - 1].hit
                or scan[(i + 1) % len(scan)].hit
            ):
                continue

            openPoints.append((
                x + math.cos(heading + reading.angle) * reading.distance,
                y + math.sin(heading + reading.angle) * reading.distance
            ))

        return openPoints

    # notice a dead sensor and switch to the backup or stop
    def checkSensor(self, hits, total, time):

        self.emptyScans = self.emptyScans + 1 if hits < 0.1 * total else 0

        if self.emptyScans < 3:

            if self.stopped:
                self.stopped = False
                self.events.append((time, "sensor recovered"))

            return

        if self.backupSensor is not None:

            self.sensor = self.backupSensor
            self.backupSensor = None
            self.emptyScans = 0
            self.turnLeft = 2 * math.pi
            self.events.append((time, "switched to backup sensor"))

        elif not self.stopped:

            self.stopped = True
            self.events.append((time, "stopped, no sensor"))

    # scan matching that keeps pulling the rover backward means wheel slip
    def checkSlip(self, correction, time):

        # fade out old values so only about the last second counts
        self.recentCorrection = self.recentCorrection * 0.8 + correction

        share = -self.recentCorrection / max(self.recentDistance, 0.01)
        moving = self.recentDistance > 0.3

        self.recentDistance *= 0.8

        if not self.slipDetected and moving and share > 0.3:

            self.slipDetected = True
            self.pathFollower.speedScale = 0.5
            self.events.append((time, "slip detected, slowing down"))

        elif self.slipDetected and moving and share < 0.1:

            self.slipDetected = False
            self.pathFollower.speedScale = 1.0
            self.events.append((time, "slip ended"))

    # choose target and create path, runs after every scan
    def plan(self):

        if self.finished or self.stopped or self.turnLeft > 0:
            return

        # replan if current movement becomes blocked
        if self.pathFollower.isBlocked():

            if self.currentTarget is not None:
                self.planner.addFailed(self.currentTarget, self.map)

            self.clearTarget()

        # finish current target
        if (
            self.currentTarget is not None
            and self.pathFollower.finished()
            and self.isFacingTarget()
        ):

            self.planner.addVisited(self.currentTarget, self.map)
            self.clearTarget()

        if self.currentTarget is None:
            self.createPath()

    def clearTarget(self):

        self.pathFollower.clearPath()
        self.currentPath = []
        self.currentTarget = None

    def createPath(self):

        x, y, _ = self.estimator.getPose()
        start = self.map.worldToGrid(x, y)

        safeCells = self.map.getSafeCells(
            self.settings.getPlanningRadius()
        )

        # if the rover is too close to a wall, first go to the closest safe cell
        exitCell = self.findExit(start, safeCells)

        if exitCell is None:
            self.countEmptyPlan()
            return

        self.frontiers = self.detector.detect(self.map)

        target = self.planner.chooseFrontier(
            exitCell,
            self.frontiers,
            self.map,
            safeCells
        )

        # a tiny unseen gap can block the way to a large frontier,
        # so look at the small gaps before giving up
        if target is not None:

            self.gapVisits = 0

        elif self.planner.unreachable > 0 and self.gapVisits < 10:

            self.gapVisits += 1

            target = self.planner.chooseFrontier(
                exitCell,
                self.gapDetector.detect(self.map),
                self.map,
                safeCells
            )

        if target is None:
            self.countEmptyPlan()
            return

        path = self.astar.findPath(
            self.map.getGrid(),
            exitCell[0],
            exitCell[1],
            target.goal[0],
            target.goal[1],
            safeCells
        )

        if not path:
            self.planner.addFailed(target, self.map)
            return

        self.emptyPlans = 0
        self.lookedAround = False
        self.currentTarget = target
        self.currentPath = [start] + self.shortenPath(path, safeCells)
        self.pathFollower.setPath(self.currentPath)

    # exploration is done when several plans in a row find nothing to do
    def countEmptyPlan(self):

        self.emptyPlans += 1

        if self.emptyPlans < 5:
            return

        # gaps between the rays can leave unseen cells right beside the rover,
        # so turn around once to fill them before giving up
        if not self.lookedAround:

            self.lookedAround = True
            self.turnLeft = 2 * math.pi
            self.emptyPlans = 0
            return

        # targets that failed earlier get one more chance
        if self.planner.failed and not self.retriedFailed:

            self.retriedFailed = True
            self.planner.failed = []
            self.emptyPlans = 0
            return

        self.finished = True

    def findExit(self, start, safeCells):

        if start in safeCells:
            return start

        reach = math.ceil(
            self.settings.getPlanningRadius() / self.map.cellSize
        )

        cells = [
            (math.hypot(x, y), start[0] + x, start[1] + y)
            for x in range(-reach, reach + 1)
            for y in range(-reach, reach + 1)
            if (start[0] + x, start[1] + y) in safeCells
        ]

        return min(cells)[1:] if cells else None

    # remove extra corners by driving straight where the whole line is safe
    def shortenPath(self, path, safeCells):

        short = [path[0]]
        index = 0

        while index < len(path) - 1:

            further = index + 1

            while further + 1 < len(path) and all(
                cell in safeCells
                for cell in self.map.getLine(
                    *path[index],
                    *path[further + 1]
                )
            ):
                further += 1

            short.append(path[further])
            index = further

        return short

    # drive and turn amounts for this time step
    def getCommand(self, dt):

        if self.stopped or self.finished:
            return 0.0, 0.0

        if self.turnLeft > 0:

            turn = min(
                self.turnLeft,
                math.radians(self.settings.turnRate) * dt
            )
            self.turnLeft -= turn

            return 0.0, turn

        # a narrow sensor must turn to the frontier to see it
        if self.pathFollower.finished() and not self.isFacingTarget():

            return 0.0, self.pathFollower.limitTurn(
                self.getTargetAngle(),
                dt
            )

        return self.pathFollower.getCommand(
            self.estimator.getPose(),
            self.map,
            dt
        )

    # angle from the front of the rover to the frontier
    def getTargetAngle(self):

        x, y, heading = self.estimator.getPose()

        targetX, targetY = self.map.gridToWorld(
            self.currentTarget.x,
            self.currentTarget.y
        )

        return self.pathFollower.wrap(
            math.atan2(targetY - y, targetX - x) - heading
        )

    def isFacingTarget(self):

        return (
            self.currentTarget is None
            or self.sensor.fieldOfView >= 360
            or abs(self.getTargetAngle()) < math.radians(10)
        )
