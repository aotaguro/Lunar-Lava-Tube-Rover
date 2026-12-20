import math

from scan_matcher import ScanMatcher


# reference run 1: odometry alone, errors are never corrected
class OdometryPose:

    def __init__(self, startPose):

        # the starting pose only decides where the map origin is
        self.pose = startPose

    # predict the new pose from the last pose and the measured movement
    def predict(self, distance, turn):

        x, y, heading = self.pose
        middle = heading + turn / 2

        self.pose = (
            x + math.cos(middle) * distance,
            y + math.sin(middle) * distance,
            heading + turn
        )

    # correct the prediction with a scan, returns how far the pose moved
    def correct(self, scan):

        return 0.0

    def getPose(self):

        return self.pose


# SLAM run: odometry predicts and scan matching corrects
class ScanMatchingPose(OdometryPose):

    def __init__(self, startPose):

        super().__init__(startPose)

        self.matcher = ScanMatcher()
        self.lastKeyPose = None

    def correct(self, scan):

        # wall points compared to the rover
        points = [
            (
                math.cos(reading.angle) * reading.distance,
                math.sin(reading.angle) * reading.distance
            )
            for reading in scan
            if reading.hit
        ]

        before = self.pose
        self.pose = self.matcher.match(self.pose, points)

        if points and self.isNewView():
            self.addToMap(points)

        # signed correction along the driving direction, used to notice slip
        return (
            (self.pose[0] - before[0]) * math.cos(before[2]) +
            (self.pose[1] - before[1]) * math.sin(before[2])
        )

    # only save scans after moving so one place is not counted many times
    def isNewView(self):

        if self.lastKeyPose is None:
            return True

        return (
            math.hypot(
                self.pose[0] - self.lastKeyPose[0],
                self.pose[1] - self.lastKeyPose[1]
            ) > 0.5
            or
            abs(self.pose[2] - self.lastKeyPose[2]) > math.radians(5)
        )

    def addToMap(self, points):

        x, y, heading = self.pose
        cosine = math.cos(heading)
        sine = math.sin(heading)

        self.matcher.addPoints([
            (
                x + cosine * pointX - sine * pointY,
                y + sine * pointX + cosine * pointY
            )
            for pointX, pointY in points
        ])

        self.lastKeyPose = self.pose


# reference run 2: the simulator gives the true pose (what the old code did)
class PerfectPose(OdometryPose):

    def __init__(self, startPose, rover):

        super().__init__(startPose)
        self.rover = rover

    def predict(self, distance, turn):

        self.pose = self.rover.getTruePose()


def createPoseEstimator(mode, startPose, rover):

    if mode == "perfect":
        return PerfectPose(startPose, rover)

    if mode == "odometry":
        return OdometryPose(startPose)

    if mode == "scan_matching":
        return ScanMatchingPose(startPose)

    raise ValueError("Unknown pose mode: " + mode)
