import math

import numpy as np

from sim.rover import getAngles, getRotation


# rotation matrix from a small turn around each world axis
def getSmallRotation(turn):

    angle = np.linalg.norm(turn)

    if angle < 1e-12:
        return np.eye(3)

    x, y, z = turn / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    return (
        np.eye(3) +
        math.sin(angle) * cross +
        (1 - math.cos(angle)) * cross @ cross
    )


# the opposite, the turn inside a rotation matrix
def getTurn(rotation):

    cosine = max(-1.0, min(1.0, (np.trace(rotation) - 1) / 2))
    angle = math.acos(cosine)

    axis = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1]
    ])

    if angle < 1e-6:
        return axis / 2

    return axis * angle / (2 * math.sin(angle))


# wall made of small flat pieces, each with a middle point and a direction
class SurfaceMap:

    CELL = 1.0
    LINE_LIMIT = 0.05

    def __init__(self, points):

        self.layers = []

        # two grids shifted by half a cell remove the jumps at cell borders
        for offset in (0.0, self.CELL / 2):
            self.layers.append((offset, *self.fitPlanes(points + offset)))

    # one number for each cell
    def getKeys(self, points):

        index = np.floor(points / self.CELL).astype(np.int64) + 4096

        return (index[:, 0] << 26) | (index[:, 1] << 13) | index[:, 2]

    # fit one plane to the points in every cell
    def fitPlanes(self, points):

        keys, group = np.unique(self.getKeys(points), return_inverse=True)
        count = np.bincount(group)

        mean = np.stack([
            np.bincount(group, points[:, axis]) / count
            for axis in range(3)
        ], axis=1)

        centered = points - mean[group]
        spread = np.empty((len(keys), 3, 3))

        for a in range(3):
            for b in range(a, 3):
                spread[:, a, b] = spread[:, b, a] = np.bincount(
                    group,
                    centered[:, a] * centered[:, b]
                ) / count

        # the direction with the least spread points out of the wall
        size, direction = np.linalg.eigh(spread)
        good = (count >= 8) & (size[:, 0] < 0.15 * size[:, 1])

        # one ring of the lidar is only a line and cannot show a flat piece
        good &= size[:, 1] > self.LINE_LIMIT * size[:, 2]

        return (
            keys[good],
            mean[good],
            direction[good, :, 0],
            np.maximum(size[good, 0], 0)
        )

    # flat piece closest to each point, in both grids
    def find(self, points):

        found = []

        for offset, keys, mean, normal, thickness in self.layers:

            if len(keys) == 0:
                continue

            wanted = self.getKeys(points + offset)
            place = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            match = np.flatnonzero(keys[place] == wanted)
            place = place[match]

            found.append((
                match,
                mean[place] - offset,
                normal[place],
                thickness[place]
            ))

        if not found:
            return None

        return [np.concatenate(part) for part in zip(*found)]


# result of matching one scan
class Match:

    def __init__(self, rotation, position, share, weak):

        self.rotation = rotation
        self.position = position

        # part of the points that lie on a known wall
        self.share = share

        # True if the walls do not show movement in some direction
        self.weak = weak


# share of the wall that must face a direction before it counts as measured
WEAK_LIMIT = 0.001


# point-to-plane scan matching
# finds the pose where the scan points lie on the known walls
def matchScan(surface, points, rotation, position, sigmas):

    startRotation, startPosition = rotation, position
    weak = False
    share = 0.0

    for _ in range(12):

        turned = points @ rotation.T
        found = surface.find(turned + position)

        if found is None or len(found[0]) < 60:
            return Match(startRotation, startPosition, 0.0, True)

        match, mean, normal, thickness = found
        arm = turned[match]

        # distance from each point to its wall
        error = np.einsum("ij,ij->i", arm + position - mean, normal)
        near = np.abs(error) < 0.6
        arm, normal, error = arm[near], normal[near], error[near]

        variance = 0.05 ** 2 + thickness[near]
        share = np.mean(np.abs(error) < 0.15) * len(error) / max(
            1,
            2 * len(points)
        )

        # points far from the wall count less
        weight = 1 / (variance * (1 + error ** 2 / (4 * variance)))

        # neighboring points have similar errors, so they are not
        # thousands of separate measurements
        weight *= min(1.0, 150 / max(1, len(error)))

        jacobian = np.hstack([np.cross(arm, normal), normal])
        weighted = jacobian * weight[:, None]
        hessian = weighted.T @ jacobian
        gradient = weighted.T @ error

        # directions where almost no wall pushes back (Zhang et al., 2016)
        strength, axes = np.linalg.eigh(
            (normal * weight[:, None]).T @ normal / weight.sum()
        )
        bad = axes[:, strength < WEAK_LIMIT]
        weak = bad.shape[1] > 0

        # stay near the odometry prediction
        prior = 1 / sigmas ** 2
        away = np.concatenate([
            getTurn(rotation @ startRotation.T),
            position - startPosition
        ])

        hessian[np.diag_indices(6)] += prior
        gradient += prior * away

        # walls say nothing about these directions, so only odometry is used
        if weak:
            blocked = np.zeros((6, bad.shape[1]))
            blocked[3:] = bad
            hessian += 1e6 * blocked @ blocked.T
            gradient += 1e6 * blocked @ (blocked.T @ away)

        change = -np.linalg.solve(hessian, gradient)

        rotation = getSmallRotation(change[:3]) @ rotation
        position = position + change[3:]

        if np.abs(change).max() < 1e-4:
            break

    return Match(rotation, position, share, weak)


# list of places the rover has been, and measured moves between them
# closing a loop adds one more move, then every place is adjusted to fit
class PoseGraph:

    def __init__(self):

        self.rotations = []
        self.positions = []

        # first place, second place, turn, move, and how exact each part is
        self.edges = []

    def add(self, rotation, position, weak):

        self.rotations.append(rotation)
        self.positions.append(position)

        if len(self.rotations) > 1:

            # moves from places with bad walls are less exact
            size = np.array(
                [0.002, 0.002, 0.003] + ([0.15] * 3 if weak else [0.02] * 3)
            )
            self.addEdge(
                len(self.rotations) - 2,
                len(self.rotations) - 1,
                *self.getMove(-2, rotation, position),
                size
            )

    # a pose as seen from one of the saved places
    def getMove(self, index, rotation, position):

        base = self.rotations[index]

        return (
            base.T @ rotation,
            base.T @ (position - self.positions[index])
        )

    def addEdge(self, first, second, turn, move, size):

        self.edges.append((first, second, turn, move, size))

    # least squares over all places, returns the largest change in meters
    def optimize(self):

        before = np.array(self.positions)
        count = len(self.rotations)

        for _ in range(6):

            hessian = np.zeros((count * 6, count * 6))
            gradient = np.zeros(count * 6)

            for first, second, turn, move, size in self.edges:

                base = self.rotations[first]
                gap = self.positions[second] - self.positions[first]

                # errors are measured along the world axes
                turnError = getTurn(
                    self.rotations[second] @ (base @ turn).T
                )
                moveError = gap - base @ move
                error = np.concatenate([turnError, moveError])

                # turning the first place also swings the second one around
                a = -np.eye(6)
                swing = base @ move
                a[3:, :3] = np.array([
                    [0, -swing[2], swing[1]],
                    [swing[2], 0, -swing[0]],
                    [-swing[1], swing[0], 0]
                ])

                weight = 1 / size ** 2
                p = slice(first * 6, first * 6 + 6)
                q = slice(second * 6, second * 6 + 6)

                hessian[p, p] += (a.T * weight) @ a
                hessian[p, q] += a.T * weight
                hessian[q, p] += weight[:, None] * a
                hessian[q, q] += np.diag(weight)
                gradient[p] += a.T @ (weight * error)
                gradient[q] += weight * error

            # the first place decides where the map is, so it never moves
            change = np.zeros(count * 6)
            change[6:] = -np.linalg.solve(hessian[6:, 6:], gradient[6:])
            change = change.reshape(count, 6)

            for i in range(1, count):
                self.rotations[i] = (
                    getSmallRotation(change[i, :3]) @ self.rotations[i]
                )
                self.positions[i] = self.positions[i] + change[i, 3:]

            if np.abs(change).max() < 1e-4:
                break

        return np.linalg.norm(
            np.array(self.positions) - before,
            axis=1
        ).max()


# one saved scan, stored compared to a place in the pose graph
class Keyframe:

    def __init__(self, place, turn, move, points, start, extra):

        self.place = place
        self.turn = turn
        self.move = move

        # wall points and sensor position compared to the rover
        self.points = points
        self.start = start

        # picture features, only used by the camera
        self.extra = extra


# reference run 1: odometry alone, errors are never corrected
class PoseEstimator:

    def __init__(self, rotation, position):

        # the starting pose only decides where the map origin is
        self.rotation = rotation
        self.position = position

        self.travelled = 0.0

        # goes up when old parts of the map moved and it must be drawn again
        self.version = 0
        self.weak = False
        self.loopsClosed = 0

    # predict the new pose from wheel distance, gyro turn and measured tilt
    def predict(self, distance, turn, pitch, roll):

        yaw = getAngles(self.rotation)[0]

        self.position = self.position + distance * getRotation(
            yaw + turn / 2,
            pitch,
            roll
        )[:, 0]

        self.rotation = getRotation(yaw + turn, pitch, roll)
        self.travelled += abs(distance)

    # correct the prediction with a scan, returns the forward correction
    def correct(self, points, start, extra=None):

        return 0.0

    def getPose(self):

        return self.rotation, self.position

    # all saved scans in world coordinates, None if nothing is saved
    def getSavedScans(self):

        return None


# reference run 2: the simulator gives the true pose
class PerfectPose(PoseEstimator):

    def __init__(self, rover):

        super().__init__(*rover.getTruePose())
        self.rover = rover

    def predict(self, distance, turn, pitch, roll):

        self.rotation, self.position = self.rover.getTruePose()


# SLAM: odometry predicts, scan matching corrects, loop closure removes drift
class LidarSlam(PoseEstimator):

    # distance between saved places, and number of scans used for matching
    PLACE_GAP = 2.0
    RECENT = 14
    NEARBY = 10

    # meters and degrees between saved scans
    SCAN_GAP = 0.4
    SCAN_TURN = 12

    def __init__(self, rotation, position, closeLoops=True):

        super().__init__(rotation, position)

        self.closeLoops = closeLoops
        self.graph = PoseGraph()
        self.keyframes = []
        self.placeTravel = []
        self.surface = None
        self.lastLoop = 0.0

    # how far odometry is trusted, three turns then three moves
    def getSigmas(self):

        return np.array([0.006, 0.006, 0.01, 0.15, 0.15, 0.15])

    def correct(self, points, start, extra=None):

        before = self.position
        forward = self.rotation[:, 0]

        if self.surface is not None and len(points) >= 100:

            match = matchScan(
                self.surface,
                self.thin(points, 900),
                self.rotation,
                self.position,
                self.getSigmas()
            )

            self.weak = match.weak

            if match.share > 0.3:
                self.rotation = match.rotation
                self.position = match.position

        self.save(points, start, extra)

        return float((self.position - before) @ forward)

    # evenly pick a limited number of points
    def thin(self, points, count):

        return points[::max(1, len(points) // count)]

    def getKeyframePose(self, keyframe):

        rotation = self.graph.rotations[keyframe.place]

        return (
            rotation @ keyframe.turn,
            rotation @ keyframe.move + self.graph.positions[keyframe.place]
        )

    # save the scan if the rover moved, and add a place now and then
    def save(self, points, start, extra):

        if len(points) < 100:
            return

        if self.keyframes:

            rotation, position = self.getKeyframePose(self.keyframes[-1])
            turn = np.linalg.norm(getTurn(self.rotation @ rotation.T))

            if (
                np.linalg.norm(self.position - position) < self.SCAN_GAP
                and turn < math.radians(self.SCAN_TURN)
            ):
                return

        newPlace = not self.keyframes or np.linalg.norm(
            self.position - self.graph.positions[-1]
        ) > self.PLACE_GAP

        if newPlace:
            self.graph.add(self.rotation, self.position, self.weak)
            self.placeTravel.append(self.travelled)

        self.keyframes.append(Keyframe(
            len(self.graph.positions) - 1,
            *self.graph.getMove(-1, self.rotation, self.position),
            points.astype(np.float32),
            start,
            extra
        ))

        if newPlace and self.closeLoops:
            self.findLoop()

        self.surface = self.createSurface(self.getLocalKeyframes())

    # newest scans plus older ones taken close to here
    # driving back through a known area then also removes drift
    def getLocalKeyframes(self):

        recent = self.keyframes[-self.RECENT:]
        older = self.keyframes[:-self.RECENT]

        if not older or self.NEARBY == 0:
            return recent

        distance = np.linalg.norm(np.array([
            self.getKeyframePose(keyframe)[1] for keyframe in older
        ]) - self.position, axis=1)

        closest = np.argsort(distance, kind="stable")[:self.NEARBY]

        return recent + [
            older[i] for i in closest if distance[i] < 6
        ]

    def createSurface(self, keyframes):

        points = []

        for keyframe in keyframes:

            rotation, position = self.getKeyframePose(keyframe)
            points.append(
                self.thin(keyframe.points, 1400) @ rotation.T + position
            )

        return SurfaceMap(np.concatenate(points))

    # look for an old place near the rover that can fix the drift
    def findLoop(self):

        if self.travelled - self.lastLoop < 6:
            return

        positions = np.array(self.graph.positions)
        old = self.travelled - np.array(self.placeTravel) > 25
        distance = np.linalg.norm(positions - self.position, axis=1)
        distance[~old] = np.inf

        place = int(np.argmin(distance))

        if distance[place] > 5:
            return

        match = self.matchOldPlace(place)

        if match is None:
            return

        rotation, position = match

        self.graph.addEdge(
            place,
            len(self.graph.positions) - 1,
            *self.graph.getMove(place, rotation, position),
            np.array([0.004, 0.004, 0.005, 0.04, 0.04, 0.04])
        )

        self.finishLoop()

    # compare the newest scan with scans saved around an old place
    def matchOldPlace(self, place):

        newest = self.keyframes[-1]

        nearby = [
            keyframe for keyframe in self.keyframes[:-self.RECENT]
            if abs(keyframe.place - place) <= 2
        ]

        if len(nearby) < 4:
            return None

        surface = self.createSurface(nearby)
        points = self.thin(newest.points, 900)

        # drift can be larger than one step, so allow more movement here
        sigmas = np.array([0.02, 0.02, 0.05, 1.0, 1.0, 1.0])

        match = matchScan(
            surface,
            points,
            self.rotation,
            self.position,
            sigmas
        )

        # reject matches that are unclear, a wrong loop ruins the whole map
        if match.weak or match.share < 0.55:
            return None

        return match.rotation, match.position

    # adjust every saved place, then move the rover with the newest one
    def finishLoop(self):

        changed = self.graph.optimize()

        self.lastLoop = self.travelled
        self.loopsClosed += 1
        self.rotation, self.position = self.getKeyframePose(
            self.keyframes[-1]
        )

        # small changes are not worth drawing the whole map again
        if changed > 0.12:
            self.version += 1

    def getSavedScans(self):

        scans = []

        for keyframe in self.keyframes:

            rotation, position = self.getKeyframePose(keyframe)

            scans.append((
                rotation @ keyframe.start + position,
                keyframe.points @ rotation.T + position
            ))

        return scans
