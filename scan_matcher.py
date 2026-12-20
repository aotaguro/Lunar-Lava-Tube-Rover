import math


# scan-to-map matching with the Normal Distributions Transform (NDT)
# method from Biber and Strasser, 2003
# each cell stores the average position and spread of the wall points inside it,
# so a cell describes a small piece of wall and which way that wall runs
class ScanMatcher:

    def __init__(self):

        # the next three values were picked with test seeds 1000 to 1005,
        # which are never used for the reported results
        # size of one NDT cell in meters
        self.cellSize = 1.5

        # how far odometry is trusted between two scans
        self.positionSigma = 0.05
        self.headingSigma = math.radians(0.5)

        # smallest wall thickness, stops cells from becoming infinitely thin
        self.minimumVariance = 0.05 ** 2

        self.cells = {}

    # four overlapping grids remove the jumps at cell borders
    def getKeys(self, x, y):

        half = self.cellSize / 2

        ix = math.floor(x / half)
        iy = math.floor(y / half)

        return (
            (ix, iy),
            (ix - 1, iy),
            (ix, iy - 1),
            (ix - 1, iy - 1)
        )

    # add wall points to the matching map
    def addPoints(self, points):

        for x, y in points:

            for key in self.getKeys(x, y):

                # count, sums of x, y, xx, xy, yy, and the finished shape
                cell = self.cells.setdefault(
                    key,
                    [0, 0.0, 0.0, 0.0, 0.0, 0.0, None]
                )

                cell[0] += 1
                cell[1] += x
                cell[2] += y
                cell[3] += x * x
                cell[4] += x * y
                cell[5] += y * y
                cell[6] = None

    # average and inverse covariance of one cell, worked out only when needed
    def getShape(self, cell):

        if cell[6] is None:

            n = cell[0]
            meanX = cell[1] / n
            meanY = cell[2] / n

            xx = cell[3] / n - meanX * meanX + self.minimumVariance
            xy = cell[4] / n - meanX * meanY
            yy = cell[5] / n - meanY * meanY + self.minimumVariance

            determinant = xx * yy - xy * xy

            cell[6] = (
                meanX,
                meanY,
                yy / determinant,
                -xy / determinant,
                xx / determinant
            )

        return cell[6]

    # how well the scan fits the map from one possible pose
    def getFit(self, pose, localPoints):

        x, y, heading = pose
        cosine = math.cos(heading)
        sine = math.sin(heading)
        total = 0.0

        for localX, localY in localPoints:

            worldX = x + cosine * localX - sine * localY
            worldY = y + sine * localX + cosine * localY

            for key in self.getKeys(worldX, worldY):

                cell = self.cells.get(key)

                # a few points are needed before a cell has a useful shape
                if cell is None or cell[0] < 4:
                    continue

                meanX, meanY, a, b, c = cell[6] or self.getShape(cell)

                dx = worldX - meanX
                dy = worldY - meanY

                total += math.exp(
                    -0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy)
                )

        # every point is in four cells
        return total / 4

    # fit of the scan minus a penalty for moving away from odometry
    def getScore(self, pose, predicted, localPoints):

        shift = (
            (pose[0] - predicted[0]) ** 2 +
            (pose[1] - predicted[1]) ** 2
        ) / self.positionSigma ** 2

        twist = (pose[2] - predicted[2]) ** 2 / self.headingSigma ** 2

        # the logarithm lets the pose jump further when the walls clearly
        # disagree with odometry, which happens during heavy wheel slip
        return (
            self.getFit(pose, localPoints)
            - math.log(1 + 0.5 * shift)
            - math.log(1 + 0.5 * twist)
        )

    # search around the predicted pose, starting with big steps then small ones
    def match(self, predicted, localPoints):

        if len(localPoints) < 5 or not self.cells:
            return predicted

        best = predicted
        bestScore = self.getScore(predicted, predicted, localPoints)

        moveStep = 0.2
        turnStep = math.radians(2)

        while moveStep > 0.01:

            improved = False

            for dx, dy, turn in [
                (moveStep, 0, 0),
                (-moveStep, 0, 0),
                (0, moveStep, 0),
                (0, -moveStep, 0),
                (0, 0, turnStep),
                (0, 0, -turnStep)
            ]:

                pose = (best[0] + dx, best[1] + dy, best[2] + turn)
                score = self.getScore(pose, predicted, localPoints)

                if score > bestScore:
                    best = pose
                    bestScore = score
                    improved = True

            # only use smaller steps when no bigger step helps
            if not improved:
                moveStep /= 2
                turnStep /= 2

        return best
