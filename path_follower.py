import math


class PathFollower:

    def __init__(self, settings):

        self.settings = settings
        self.path = []
        self.currentIndex = 0
        self.blocked = False
        self.blockedFrames = 0

        # lowered when wheel slip is noticed
        self.speedScale = 1.0

        # steps where the rover moved while its map said it was not clear
        self.recoveryMoves = 0

    # give follower a new path
    def setPath(self, path):

        self.path = path
        self.currentIndex = 1 if len(path) > 1 else 0
        self.blocked = False
        self.blockedFrames = 0

    # clear current path
    def clearPath(self):

        self.setPath([])

    # work out how far to drive and turn during this step
    # only the estimated pose and the rover's own map are used
    def getCommand(self, pose, gridMap, dt):

        if self.finished():
            return 0.0, 0.0

        x, y, heading = pose

        targetX, targetY = gridMap.gridToWorld(
            *self.path[self.currentIndex]
        )

        distance = math.hypot(targetX - x, targetY - y)

        if distance < 0.2:
            self.currentIndex += 1
            self.blockedFrames = 0
            return 0.0, 0.0

        angle = self.wrap(
            math.atan2(targetY - y, targetX - x) - heading
        )

        turn = self.limitTurn(angle, dt)

        # turn on the spot first when facing the wrong way
        if abs(angle) > math.radians(10):
            return 0.0, turn

        movement = min(
            self.settings.speed * self.speedScale * dt,
            distance
        )

        if not self.isMoveSafe(pose, movement, turn, gridMap):
            self.setBlocked()
            return 0.0, 0.0

        self.blockedFrames = 0

        return movement, turn

    # every cell under the rover must be observed free before it moves there
    def isMoveSafe(self, pose, movement, turn, gridMap):

        x, y, heading = pose
        radius = self.settings.getBodyRadius()

        unsafe = gridMap.countUnsafeCells(
            x + math.cos(heading + turn / 2) * movement,
            y + math.sin(heading + turn / 2) * movement,
            radius
        )

        if unsafe == 0:
            return True

        # if the map changed and the rover is already on unsafe cells,
        # it may only make moves that do not cover more of them
        if unsafe <= gridMap.countUnsafeCells(x, y, radius):
            self.recoveryMoves += 1
            return True

        return False

    # turn as fast as allowed without passing the wanted angle
    def limitTurn(self, angle, dt):

        limit = math.radians(self.settings.turnRate) * dt

        return max(-limit, min(limit, angle))

    # keep an angle between -180 and 180 degrees
    def wrap(self, angle):

        return math.atan2(math.sin(angle), math.cos(angle))

    def setBlocked(self):

        self.blockedFrames += 1

        if self.blockedFrames >= 3:
            self.blocked = True

    def isBlocked(self):

        return self.blocked

    def finished(self):

        return self.currentIndex >= len(self.path)
