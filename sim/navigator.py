import math

import numpy as np

from sim.mapping import SAFE, UNKNOWN, VoxelMap, shift
from sim.planning import (
    FreeSpace,
    FrontierPlanner,
    PathFollower,
    countUnsafe,
    findEscape,
    findFrontiers,
    findPath,
    findStartHeading
)
from sim.rover import getAngles, wrap
from sim.settings import COMPACT, WIDE


# everything the rover works out by itself
# it only gets odometry and sensor readings, never the true pose or cave
class Navigator:

    # radius of the safe landing spot in meters
    LANDING_SIZE = 2.6

    MOST_RETRIES = 2
    MOST_ESCAPES = 4

    # new touches, or bumps of any kind, without driving 1 m freely
    # before the rover waits for help
    # bumps can come many times per second, so they also need to last a while
    MOST_TOUCHES = 10
    MOST_BUMPS = 60
    MOST_STUCK_TIME = 120.0

    def __init__(self, settings, sensor, estimator, bounds):

        self.settings = settings
        self.sensor = sensor
        self.estimator = estimator

        # function that returns a backup sensor and its estimator
        self.createBackup = None

        self.map = VoxelMap(bounds, settings)
        self.mapVersion = 0
        self.planner = FrontierPlanner(settings)
        self.follower = PathFollower(settings)

        self.stance = WIDE
        self.ground = None
        self.frontiers = []
        self.target = None
        self.path = []

        # points of the last scan in world coordinates, only for drawing
        self.lastPoints = np.empty((0, 3))

        # a sensor that cannot see behind itself starts with one full turn
        self.turnLeft = 0.0 if sensor.fullCircle else 2 * math.pi

        # a camera cannot see the ground right beside the rover, so the spot
        # where the rover was put down has to count as safe
        self.landed = sensor.fullCircle

        # places that felt solid, and distance left to back away from one
        self.touchedPoints = []
        self.backOff = 0.0
        self.lastMove = 1

        # moves left to get out of a tight spot, and tries in a row
        self.escape = []
        self.escapes = 0

        # bumps in a row while trying to get free, and the distance driven
        # since the last one, a new path alone does not mean the rover is free
        self.bumps = 0
        self.freeDistance = 0.0
        self.freeSince = 0.0
        self.touches = 0
        self.turnBlocked = False

        # places where a path was blocked
        self.blockedPlaces = []

        self.finished = False
        self.lookedAround = False

        # how many more times nearby hazards can be checked again,
        # and the amount of safe ground when that was last refilled
        self.retries = self.MOST_RETRIES
        self.lastSafe = 0

        # where the camera last turned around to look for a better view
        self.searchedAt = None

        # where a stance change failed, so it is not tried again right there
        self.stanceFailed = None

        # sensor lost with no backup, the rover stops where it is
        self.emptyScans = 0
        self.stopped = False

        # slip detection
        self.recentCorrection = 0.0
        self.recentDistance = 0.0
        self.slipDetected = False

        # scans where the walls did not show every direction
        self.weakScans = 0
        self.scans = 0

        # list of (time, text) for the results
        self.events = []

    # use encoder and IMU readings to predict the new pose
    def predict(self, distance, turn, pitch, roll):

        self.recentDistance += distance
        self.estimator.predict(distance, turn, pitch, roll)

        self.freeDistance += abs(distance)

        if self.freeDistance > 1.0:
            self.bumps = 0
            self.touches = 0

    # take a scan, correct the pose, then add the scan to the map
    def sense(self, time):

        scan = self.sensor.scan()
        self.checkSensor(scan.returned, time)

        correction = self.estimator.correct(
            scan.points,
            scan.start,
            scan.features
        )
        self.checkSlip(correction, time)

        self.scans += 1
        self.weakScans += self.estimator.weak

        # a closed loop moved old scans, so build the map again
        if self.estimator.version != self.mapVersion:

            self.mapVersion = self.estimator.version
            self.rebuildMap()
            self.events.append((time, "loop closed"))

        rotation, position = self.estimator.getPose()
        self.lastPoints = scan.points @ rotation.T + position

        self.map.addScan(rotation @ scan.start + position, self.lastPoints)
        self.map.addFootprint(rotation, position, self.stance)

        if not self.landed:
            self.map.addLanding(rotation, position, self.LANDING_SIZE)
            self.landed = True

        self.ground = self.map.getGround(self.stance)

    def rebuildMap(self):

        self.map.clear()

        for keyframe in self.estimator.keyframes:

            rotation, position = self.estimator.getKeyframePose(keyframe)

            self.map.addScan(
                rotation @ keyframe.start + position,
                keyframe.points @ rotation.T + position
            )
            self.map.addFootprint(rotation, position, COMPACT)

        self.map.addTouched(self.touchedPoints)

        # cells moved, so the old path may no longer be right
        self.clearTarget()

    # notice a dead sensor and switch to the backup or stop
    def checkSensor(self, returned, time):

        self.emptyScans = self.emptyScans + 1 if returned < 0.05 else 0

        # a camera can face a dark or very close wall, so it first turns
        # around once to look for a better view
        limit = 3

        if not self.sensor.fullCircle:

            # only one search turn in each place, because a full turn ends
            # facing the same dark wall again and would start over forever
            position = self.estimator.getPose()[1][:2]

            if self.emptyScans == 3 and (
                self.searchedAt is None
                or math.dist(position, self.searchedAt) > 1.0
            ):
                self.searchedAt = position
                self.clearTarget()
                self.turnLeft = 2 * math.pi

            limit += 360 / (
                self.settings.cameraTurnRate * self.settings.scanPeriod
            )

        if self.emptyScans < limit:

            if self.stopped:
                self.stopped = False
                self.events.append((time, "sensor recovered"))

            return

        if self.createBackup is not None:

            self.sensor, self.estimator = self.createBackup(
                *self.estimator.getPose()
            )
            self.createBackup = None
            self.mapVersion = self.estimator.version
            self.emptyScans = 0
            self.turnLeft = 2 * math.pi
            self.clearTarget()
            self.events.append((time, "switched to backup sensor"))

        elif not self.stopped:

            self.stopped = True
            self.events.append((time, "stopped, no sensor"))

    # scan matching that keeps pulling the rover backward means wheel slip
    def checkSlip(self, correction, time):

        # fade out old values so only the last few seconds count
        self.recentCorrection = self.recentCorrection * 0.7 + correction

        share = -self.recentCorrection / max(self.recentDistance, 0.01)
        moving = self.recentDistance > 0.5

        self.recentDistance *= 0.7

        if not self.slipDetected and moving and share > 0.3:

            self.slipDetected = True
            self.follower.speedScale = 0.5
            self.events.append((time, "slip detected, slowing down"))

        elif self.slipDetected and moving and share < 0.1:

            self.slipDetected = False
            self.follower.speedScale = 1.0
            self.events.append((time, "slip ended"))

    # choose target and create path, runs after every scan
    def plan(self, time):

        if self.bumps == 0:
            self.freeSince = time

        # wedged in, more tries would only hit the same rocks again
        if not self.finished and (
            self.touches >= self.MOST_TOUCHES or (
                self.bumps >= self.MOST_BUMPS
                and time - self.freeSince > self.MOST_STUCK_TIME
            )
        ):

            self.map.restoreHazards()
            self.finished = True
            self.backOff = self.turnLeft = 0.0
            self.escape = []
            self.events.append((time, "stuck"))
            return

        if (
            self.finished or self.stopped
            or self.turnLeft or self.backOff or self.escape
        ):
            return

        if self.target is not None:

            # replan if current movement becomes blocked
            if self.follower.blocked:
                self.countBlocked()
                self.clearTarget()

            # finish current target
            elif self.follower.isFinished() and self.isFacingTarget():
                self.planner.addDone(self.target, self.map)
                self.clearTarget()

            # the frontier was already seen from further away
            elif not self.isStillFrontier():
                self.clearTarget()

        if self.target is None:
            self.createPath(time)

    # the motors stalled, so something is there that the map does not show
    # touched is False when a leg felt a drop and stopped the move instead
    def handleBump(self, distance, touched=True, turn=0.0):

        if distance:
            self.lastMove = 1 if distance > 0 else -1

        rotation, position = self.estimator.getPose()
        yaw = getAngles(rotation)[0]

        # mark the ground just outside the end of the rover that hit
        if distance and not self.backOff:

            reach = self.lastMove * (
                self.stance.length / 2 + self.settings.cellSize / 2
            )

            for side in np.linspace(-0.5, 0.5, 5) * self.stance.width:

                self.touchedPoints.append((
                    position[0] + math.cos(yaw) * reach - math.sin(yaw) * side,
                    position[1] + math.sin(yaw) * reach + math.cos(yaw) * side,
                    self.stance.width
                ))

            self.map.addTouched(self.touchedPoints)

        # drive away the other way, also if the last try to leave was blocked
        # if both ways are blocked, turn a little before trying again
        self.bumps += 1
        self.touches += touched
        self.freeDistance = 0.0
        self.backOff = -self.lastMove * 0.5
        self.lastMove = -self.lastMove
        self.turnLeft = 0.0
        self.escape = []

        # turning a little more each time tries every way out in the end
        if self.bumps % 3 == 0:
            self.turnLeft = math.radians(25)

        # a turn that was stopped is undone first, the way back was free
        elif not distance and turn and not self.turnBlocked:
            self.backOff = 0.0
            self.turnLeft = -math.copysign(math.radians(20), turn)

        self.turnBlocked = not distance

        if self.target is not None:
            self.countBlocked()
            self.clearTarget()

    # a leg found no ground or hit something while changing the stance
    def handleStanceBlocked(self, stance):

        position = self.estimator.getPose()[1][:2]
        self.stanceFailed = (position, self.stance)
        self.stance = stance

        if self.target is not None:
            self.countBlocked()
            self.clearTarget()

    # moves to a nearby pose from which ground further away can be reached
    # the map cells are lined up with the rover, so a passage can look too
    # narrow from one spot and wide enough from a spot 10 cm to the side
    def findWiderPlace(self, position, yaw, reached, stances):

        near = reached.copy()

        for _ in range(round(1.5 / self.settings.cellSize)):
            for i, j in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                near |= shift(near, i, j, False)

        spaces = {}

        def isGoal(pose, heading):

            cell = self.map.toCell(pose[0], pose[1])
            middle = self.map.toWorld(*cell)
            offset = pose[0] - middle[0], pose[1] - middle[1]
            place = [round(value / 0.1) for value in offset]

            for stance in stances:

                key = (stance.name, *place)

                if key not in spaces:
                    spaces[key] = FreeSpace(
                        self.map.getGround(stance),
                        stance,
                        self.settings,
                        offset
                    ), []

                space, areas = spaces[key]

                if not space.isFree(*cell, heading):
                    continue

                # all poses in one connected area can reach the same ground
                for area, isBetter in areas:
                    if area[cell]:
                        break

                else:
                    area = space.getSteps((*cell, heading)) >= 0
                    isBetter = (area & ~near).sum() >= 3
                    areas.append((area, isBetter))

                if isBetter:
                    return True

            return False

        return findEscape(
            position[0],
            position[1],
            yaw,
            self.stance,
            self.map.getGround(self.stance),
            self.map,
            self.settings.clearance,
            isGoal
        )

    # give up on a target after it was blocked a few times
    def countBlocked(self):

        x, y = self.map.toWorld(self.target.i, self.target.j)
        self.blockedPlaces.append((x, y))

        near = sum(
            math.hypot(x - oldX, y - oldY) < 1.5
            for oldX, oldY in self.blockedPlaces
        )

        if near >= 6:
            self.planner.addDone(self.target, self.map)

    def isStillFrontier(self):

        i, j = self.target.i, self.target.j
        around = self.ground[
            max(0, i - 2):i + 3,
            max(0, j - 2):j + 3
        ]

        return bool((around == UNKNOWN).any())

    def clearTarget(self):

        self.follower.clearPath()
        self.target = None
        self.path = []

    def createPath(self, time):

        rotation, position = self.estimator.getPose()
        yaw = getAngles(rotation)[0]
        heading = round(yaw / (math.pi / 4)) % 8
        cell = self.map.toCell(position[0], position[1])

        if self.planner.startCell is None:
            self.planner.startCell = cell

        # an opening must be at least as wide as the narrow stance
        smallest = max(2, round(COMPACT.width / self.settings.cellSize))

        # try the stable wide stance first, then pull the legs in
        stances = [WIDE]

        if self.settings.canChangeStance:
            stances.append(COMPACT)

        boxedIn = True

        # what the rover can reach from here in any stance
        reached = None

        middle = self.map.toWorld(*cell)
        offset = position[0] - middle[0], position[1] - middle[1]

        # first only frontiers that can be seen well, then ones further away
        tries = [
            (stance, viewDistance)
            for viewDistance in (
                self.planner.VIEW_DISTANCE,
                self.planner.FAR_DISTANCE
            )
            for stance in stances
        ]

        for stance, viewDistance in tries:

            ground = self.map.getGround(stance)
            space = FreeSpace(ground, stance, self.settings, offset)

            place = (
                position[0],
                position[1],
                yaw,
                stance,
                ground,
                self.map
            )

            # every new wheel place must already be known as safe
            if stance is not self.stance and countUnsafe(*place):
                continue

            # the map said this stance fits here before, but the legs hit
            if stance is not self.stance and self.stanceFailed and (
                stance is self.stanceFailed[1]
                and math.dist(position[:2], self.stanceFailed[0]) < 1.0
            ):
                continue

            startHeading = findStartHeading(*place, self.settings.clearance)

            if startHeading is not None:
                start = (*cell, startHeading)

            else:

                # in a tight spot, first move to where a path can start
                if self.escapes < self.MOST_ESCAPES:

                    escape = findEscape(*place, self.settings.clearance)

                    if escape:

                        self.escapes += 1
                        self.escape = escape
                        self.ground = ground

                        if stance is not self.stance:
                            self.stance = stance
                            self.events.append((time, stance.name + " stance"))

                        return

                # last try, aim for the closest free pose anyway
                start = space.findStart(*cell, heading, 3)

                if start is None:
                    continue

            boxedIn = False

            self.frontiers = findFrontiers(
                self.map.getEdges(ground),
                smallest,
                2.5 / self.settings.cellSize
            )

            steps = space.getSteps(start)
            choices = self.planner.rank(
                self.frontiers,
                steps,
                self.map,
                viewDistance
            )

            reached = steps >= 0 if reached is None else reached | (steps >= 0)

            if choices:

                target = choices[0]
                path = findPath(space, start, target.goal)

                if stance is not self.stance:
                    self.stance = stance
                    self.events.append((time, stance.name + " stance"))

                self.ground = ground
                self.target = target
                self.path = path
                self.lookedAround = False
                self.escapes = 0

                # the first point is the rover itself
                here = (*cell, start[2], False)
                self.follower.setPath([here] + path, self.map, offset)
                return

        # a wall right behind the rover can leave no room to turn, so it
        # can only reach a strip of ground, try to move to more open ground
        if (
            reached is not None and self.frontiers
            and self.escapes < self.MOST_ESCAPES
        ):
            escape = self.findWiderPlace(position, yaw, reached, stances)

            if escape:
                self.escapes += 1
                self.escape = escape
                return

        # gaps between the rays can leave unseen cells right beside the
        # rover, so turn around once to fill them before giving up
        if not self.lookedAround:

            self.lookedAround = True
            self.turnLeft = 2 * math.pi
            return

        # a map that grew a lot since the last time is worth more tries
        safe = int((self.ground == SAFE).sum())

        if safe > self.lastSafe + 10 / self.settings.cellSize ** 2:
            self.retries = self.MOST_RETRIES
            self.lastSafe = safe

        # old errors in the map can look like a wall all around the rover,
        # so hazards close by are erased and measured once more
        if self.retries > 0:

            self.retries -= 1
            self.lookedAround = False
            self.escapes = 0
            self.planner.done.clear()
            self.blockedPlaces.clear()
            self.map.forgetHazards(ground, *cell, 6.0)
            self.events.append((time, "checking hazards again"))
            return

        self.map.restoreHazards()
        self.finished = True
        self.events.append((time, "boxed in" if boxedIn else "finished"))

    # largest turn in one time step
    def getTurnLimit(self, dt):

        return dt * math.radians(
            self.settings.turnRate if self.sensor.fullCircle
            else self.settings.cameraTurnRate
        )

    # drive and turn amounts for this time step
    def getCommand(self, dt):

        if self.stopped or self.finished:
            return 0.0, 0.0

        limit = self.getTurnLimit(dt)

        if self.backOff and not self.turnLeft:

            # half speed, because the space behind may also be tight
            most = self.settings.speed * 0.5 * dt
            movement = max(-most, min(most, self.backOff))
            self.backOff -= movement

            if abs(self.backOff) < 1e-6:
                self.backOff = 0.0

            return movement, 0.0

        if self.turnLeft:

            turn = max(-limit, min(limit, self.turnLeft))
            self.turnLeft -= turn

            if abs(self.turnLeft) < 1e-6:
                self.turnLeft = 0.0

            return 0.0, turn

        if self.escape:
            return self.getEscapeCommand(limit, dt)

        if self.target is None:
            return 0.0, 0.0

        # a narrow sensor must turn to the frontier to see it
        if self.follower.isFinished():

            if self.isFacingTarget():
                return 0.0, 0.0

            angle = self.getTargetAngle()

            return 0.0, max(-limit, min(limit, angle))

        rotation, position = self.estimator.getPose()

        return self.follower.getCommand(
            position[0],
            position[1],
            getAngles(rotation)[0],
            self.stance,
            self.ground,
            self.map,
            self.getTurnLimit(dt),
            dt
        )

    # follow the escape moves one after another, checking every step
    def getEscapeCommand(self, limit, dt):

        turn, distance = self.escape[0]
        most = self.settings.speed * 0.5 * dt

        stepTurn = max(-limit, min(limit, turn))
        step = max(-most, min(most, distance))

        rotation, position = self.estimator.getPose()

        if not self.follower.isMoveSafe(
            position[0],
            position[1],
            getAngles(rotation)[0],
            step,
            stepTurn,
            self.stance,
            self.ground,
            self.map
        ):
            self.escape = []
            return 0.0, 0.0

        self.escape[0] = (turn - stepTurn, distance - step)

        if abs(turn - stepTurn) + abs(distance - step) < 1e-6:
            self.escape = self.escape[1:]

        return step, stepTurn

    # angle from the front of the rover to the frontier
    def getTargetAngle(self):

        rotation, position = self.estimator.getPose()
        x, y = self.map.toWorld(self.target.i, self.target.j)

        return wrap(
            math.atan2(y - position[1], x - position[0]) -
            getAngles(rotation)[0]
        )

    def isFacingTarget(self):

        return (
            self.sensor.fullCircle
            or abs(self.getTargetAngle()) < math.radians(15)
        )
