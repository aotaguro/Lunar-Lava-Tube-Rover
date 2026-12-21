import cv2
import numpy as np

from sim.slam import LidarSlam, getSmallRotation, getTurn


# feature based stereo SLAM, like a small version of ORB-SLAM2
# corners in the picture are matched with corners seen before,
# then the pose is moved until they line up
class VisualSlam(LidarSlam):

    RECENT = 8
    NEARBY = 8

    def __init__(self, rotation, position, camera, closeLoops=True):

        super().__init__(rotation, position, closeLoops)

        self.camera = camera
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        # corners matched in the last picture
        self.matched = 0

        # pictures in a row without a match, the odometry gets less
        # exact during that time
        self.missed = 0

    def correct(self, points, start, extra=None):

        before = self.position
        forward = self.rotation[:, 0]

        if self.keyframes:

            match = self.matchPicture(
                self.getLocalKeyframes(),
                extra,
                start,
                12,
                self.getSigmas() * (1 + self.missed)
            )

            # without enough corners only odometry is left
            self.weak = match is None
            self.missed = min(self.missed + 1, 8) if self.weak else 0

            if match is not None:
                self.rotation, self.position = match

        self.save(points, start, extra)

        return float((self.position - before) @ forward)

    # wheels are exact over one step, even slipping badly is under 0.3 m
    def getSigmas(self):

        return np.array([0.006, 0.006, 0.01, 0.08, 0.08, 0.08])

    # newest pictures plus older ones from close by that look the same way
    def getLocalKeyframes(self):

        choices = []

        for keyframe in self.keyframes[:-self.RECENT]:

            rotation, position = self.getKeyframePose(keyframe)
            distance = np.linalg.norm(position - self.position)

            if distance < 5 and rotation[:, 0] @ self.rotation[:, 0] > 0.8:
                choices.append((distance, len(choices), keyframe))

        return self.keyframes[-self.RECENT:] + [
            choice[2] for choice in sorted(choices)[:self.NEARBY]
        ]

    # the picture method does not need wall pieces
    def createSurface(self, keyframes):

        return None

    # find the pose where old corners land on the matching pixels
    def matchPicture(self, keyframes, features, mount, least, sigmas):

        self.matched = 0

        if features is None:
            return None

        _, codes, pixels = features
        places = []
        oldCodes = []

        for keyframe in keyframes:

            if keyframe.extra is None:
                continue

            rotation, position = self.getKeyframePose(keyframe)
            places.append(keyframe.extra[0] @ rotation.T + position)
            oldCodes.append(keyframe.extra[1])

        if not places:
            return None

        places = np.concatenate(places)

        # the same corner is saved in many pictures, so the usual
        # best against second best test is replaced by a distance limit
        pairs = [
            pair for pair in self.matcher.match(
                codes,
                np.concatenate(oldCodes)
            )
            if pair.distance < 48
        ]

        if len(pairs) < least:
            return None

        places = places[[pair.trainIdx for pair in pairs]]
        pixels = pixels[[pair.queryIdx for pair in pairs]]

        camera = self.camera
        middle = (camera.width - 1) / 2, (camera.height - 1) / 2

        # random tries find the group of matches that agree with each other
        axes = self.rotation @ camera.axes
        eye = self.rotation @ mount + self.position
        turn, _ = cv2.Rodrigues(axes.T)

        worked, _, _, inside = cv2.solvePnPRansac(
            places,
            pixels,
            np.array([
                [camera.focal, 0, middle[0]],
                [0, camera.focal, middle[1]],
                [0, 0, 1]
            ]),
            None,
            turn,
            -axes.T @ eye,
            useExtrinsicGuess=True,
            iterationsCount=200,
            reprojectionError=2.5
        )

        if not worked or inside is None or len(inside) < max(
            least,
            len(pairs) * 0.2
        ):
            return None

        inside = inside.ravel()

        return self.refine(
            places[inside],
            pixels[inside],
            mount,
            middle,
            sigmas
        )

    # least squares on the good matches, staying near the odometry prediction
    def refine(self, places, pixels, mount, middle, sigmas):

        camera = self.camera
        rotation, position = self.rotation, self.position
        prior = 1 / sigmas ** 2

        for _ in range(8):

            axes = rotation @ camera.axes
            arm = places - position
            local = (arm - rotation @ mount) @ axes
            depth = np.maximum(local[:, 2], 0.2)

            error = camera.focal * local[:, :2] / depth[:, None] + (
                np.array(middle) - pixels
            )

            size = np.linalg.norm(error, axis=1)
            weight = 1 / (1 + (size / 2) ** 2)

            # how the two pixel values change with the local point
            scale = camera.focal / depth
            byPoint = np.zeros((len(places), 2, 3))
            byPoint[:, 0, 0] = byPoint[:, 1, 1] = scale
            byPoint[:, :, 2] = -scale[:, None] * (
                local[:, :2] / depth[:, None]
            )

            byWorld = byPoint @ axes.T
            jacobian = np.concatenate([
                np.cross(arm[:, None, :], -byWorld),
                -byWorld
            ], axis=2)

            away = np.concatenate([
                getTurn(rotation @ self.rotation.T),
                position - self.position
            ])

            weighted = jacobian * weight[:, None, None]
            hessian = np.einsum("nij,nik->jk", weighted, jacobian)
            gradient = np.einsum("nij,ni->j", weighted, error)

            hessian[np.diag_indices(6)] += prior
            gradient += prior * away

            change = -np.linalg.solve(hessian, gradient)
            rotation = getSmallRotation(change[:3]) @ rotation
            position = position + change[3:]

            if np.abs(change).max() < 1e-5:
                break

        # the wheels cannot be this wrong, so the corners were matched wrong
        if (
            np.linalg.norm(position - self.position) > 4 * sigmas[3]
            or np.linalg.norm(getTurn(rotation @ self.rotation.T))
            > 4 * sigmas[2]
        ):
            return None

        self.matched = len(places)

        return rotation, position

    # recognize an old place from its corners
    def matchOldPlace(self, place):

        newest = self.keyframes[-1]

        nearby = [
            keyframe for keyframe in self.keyframes[:-self.RECENT]
            if abs(keyframe.place - place) <= 1
        ]

        sigmas = np.array([0.02, 0.02, 0.1, 1.0, 1.0, 1.0])

        return self.matchPicture(
            nearby,
            newest.extra,
            newest.start,
            30,
            sigmas
        )
