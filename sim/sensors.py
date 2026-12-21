import math

import cv2
import numpy as np
from panda3d.core import (
    Camera,
    FrameBufferProperties,
    GraphicsEngine,
    GraphicsOutput,
    GraphicsPipe,
    GraphicsPipeSelection,
    LMatrix4,
    NodePath,
    PerspectiveLens,
    Shader,
    Texture,
    WindowProperties
)


# what the rover gets from one look at the cave
class Scan:

    def __init__(self, points, start, returned, features=None):

        # wall points and sensor position, both compared to the rover
        self.points = points
        self.start = start

        # share of rays or picture points that gave a distance
        self.returned = returned

        # picture features, only used by the camera
        self.features = features


# spinning 3D lidar with noise
# the true pose is only used here to create the readings
class Lidar:

    def __init__(self, rover, world, settings, random):

        self.rover = rover
        self.world = world
        self.settings = settings
        self.random = random
        self.fullCircle = settings.fieldOfView >= 360

        # set to True to simulate a broken sensor
        self.failed = False

        # ray directions compared to the rover
        up = self.beamAngles = self.getBeamAngles(settings.beams)

        # range of every ray in the last scan, only for drawing
        self.lastDistances = np.full(
            settings.beams * settings.raysPerBeam,
            np.inf
        )

        around = np.radians(np.linspace(
            -settings.fieldOfView / 2,
            settings.fieldOfView / 2,
            settings.raysPerBeam,
            endpoint=not self.fullCircle
        ))

        up, around = np.meshgrid(up, around)

        self.directions = np.stack([
            np.cos(up) * np.cos(around),
            np.cos(up) * np.sin(around),
            np.sin(up)
        ], axis=-1).reshape(-1, 3)

    # most beams point down and hit flat ground at even distances, so no
    # rings of ground are skipped, the others look at walls and ceiling
    def getBeamAngles(self, beams):

        ground = round(beams * 0.62)
        height = self.rover.stance.height + 0.15

        return np.concatenate([
            -np.arctan2(height, np.linspace(1.1, 6.0, ground)),
            np.radians(np.linspace(-11, 36, beams - ground))
        ])

    # take one scan and return only points compared to the rover
    def scan(self):

        # the lidar sits on top of the body
        start = np.array([0.0, 0.0, self.rover.stance.height + 0.15])

        if self.failed:
            return Scan(np.empty((0, 3)), start, 0.0)

        rotation, position = self.rover.getTruePose()

        distances = self.world.castRays(
            rotation @ start + position,
            self.directions @ rotation.T,
            self.settings.maxRange
        )

        self.lastDistances = distances

        # add measurement errors
        hit = np.isfinite(distances)
        hit &= self.random.random(len(hit)) >= self.settings.dropoutChance

        measured = distances[hit] + self.random.normal(
            0,
            self.settings.rangeNoise,
            hit.sum()
        )

        return Scan(
            start + self.directions[hit] * measured[:, None],
            start,
            hit.mean()
        )


# the only light is the headlights, and it gets weaker with distance
HEADLIGHT_SHADER = Shader.make(
    Shader.SL_GLSL,
    """
    #version 150
    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelViewMatrix;
    uniform mat3 p3d_NormalMatrix;
    in vec4 p3d_Vertex;
    in vec3 p3d_Normal;
    in vec2 p3d_MultiTexCoord0;
    out vec3 place;
    out vec3 normal;
    out vec2 picture;

    void main() {
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
        place = (p3d_ModelViewMatrix * p3d_Vertex).xyz;
        normal = p3d_NormalMatrix * p3d_Normal;
        picture = p3d_MultiTexCoord0;
    }
    """,
    """
    #version 150
    uniform sampler2D p3d_Texture0;
    uniform float brightness;
    uniform float side;
    in vec3 place;
    in vec3 normal;
    in vec2 picture;
    out vec4 color;

    float getLight(vec3 lamp) {
        vec3 path = lamp - place;
        float distance = length(path);
        vec3 direction = path / distance;
        float angle = abs(dot(normalize(normal), direction));
        float cone = smoothstep(0.45, 0.8, direction.z);
        return angle * cone * 14.0 / (2.0 + distance * distance);
    }

    void main() {
        // the lamps stay in place on the rover, so the second camera sees
        // the same light as the first one
        float light = getLight(vec3(side - 0.5, 0.2, 0.0))
                    + getLight(vec3(side + 0.5, 0.2, 0.0));
        vec3 rock = texture(p3d_Texture0, picture).rgb;
        vec3 seen = rock * light * brightness;

        // bright parts level off instead of turning pure white
        color = vec4(pow(seen / (1.0 + seen * 0.6), vec3(0.6)), 1.0);
    }
    """
)


# two cameras side by side that take real rendered pictures
class StereoCamera:

    def __init__(self, rover, world, settings, random, window=None):

        self.rover = rover
        self.settings = settings
        self.random = random
        self.fullCircle = False
        self.failed = False

        self.width = settings.imageWidth
        self.height = settings.imageHeight

        # pixels per unit at one unit away
        self.focal = self.width / 2 / math.tan(
            math.radians(settings.cameraView / 2)
        )

        # axes of the camera compared to the rover: right, down and forward
        pitch = math.radians(settings.cameraPitch)

        self.axes = np.array([
            [0.0, -1.0, 0.0],
            [math.sin(pitch), 0.0, -math.cos(pitch)],
            [math.cos(pitch), 0.0, math.sin(pitch)]
        ]).T

        self.createScene(world, window)

        # dense distances from the two pictures
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=7,
            P1=8 * 49,
            P2=32 * 49,
            disp12MaxDiff=1,
            uniquenessRatio=12,
            speckleWindowSize=200,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        self.detector = cv2.ORB_create(
            nfeatures=900,
            fastThreshold=9
        )

        # like a real camera, darker when the last picture was too bright
        self.exposure = 1.0

        # last left picture, shown in the viewer
        self.picture = np.zeros((self.height, self.width, 3), np.uint8)

    # separate copy of the cave that only has headlights
    def createScene(self, world, window):

        self.scene = NodePath("CameraScene")
        world.cave.copyTo(self.scene)
        self.scene.setShader(HEADLIGHT_SHADER, 1)
        self.scene.setShaderInput("brightness", self.settings.headlights)

        self.engine = GraphicsEngine.getGlobalPtr()

        pipe = (
            window.getPipe() if window
            else GraphicsPipeSelection.getGlobalPtr().makeDefaultPipe()
        )

        properties = FrameBufferProperties()
        properties.setRgbColor(True)
        properties.setRgbaBits(8, 8, 8, 0)
        properties.setDepthBits(24)

        # left picture on top and right picture below it
        size = WindowProperties.size(self.width, self.height * 2)
        place = [self.engine, pipe, "StereoCamera", -10, properties, size]

        if window:
            self.buffer = self.engine.makeOutput(
                *place[1:],
                GraphicsPipe.BFRefuseWindow,
                window.getGsg(),
                window
            )
        else:
            self.buffer = self.engine.makeOutput(
                *place[1:],
                GraphicsPipe.BFRefuseWindow
            )

        if self.buffer is None:
            raise RuntimeError("This computer could not open a camera buffer")

        self.texture = Texture()
        self.buffer.addRenderTexture(
            self.texture,
            GraphicsOutput.RTMCopyRam
        )
        self.buffer.setClearColor((0, 0, 0, 1))

        lens = PerspectiveLens()
        lens.setFilmSize(self.width, self.height)
        lens.setFocalLength(self.focal)
        lens.setNearFar(0.2, 60)

        self.cameras = []

        for number, (low, high) in enumerate([(0.5, 1), (0, 0.5)]):

            camera = Camera("Camera" + str(number), lens)

            # the second camera is to the right, so the lamps move left for it
            state = NodePath("state")
            state.setShaderInput(
                "side",
                -self.settings.stereoBaseline * number
            )
            camera.setInitialState(state.getState())

            path = self.scene.attachNewNode(camera)
            self.buffer.makeDisplayRegion(0, 1, low, high).setCamera(path)
            self.cameras.append(path)

        # only draw when a picture is needed
        self.buffer.setActive(False)

    # give the drawing buffer back when a run is replaced
    def close(self):

        self.engine.removeWindow(self.buffer)

    # position of the left camera compared to the rover
    def getMount(self):

        return np.array([
            self.rover.stance.length / 2 - 0.2,
            self.settings.stereoBaseline / 2,
            self.rover.stance.height + 0.1
        ])

    # draw both pictures from the true pose and add camera noise
    def takePictures(self):

        rotation, position = self.rover.getTruePose()
        right, down, forward = (rotation @ self.axes).T
        mount = rotation @ self.getMount() + position

        for number, path in enumerate(self.cameras):

            place = mount + right * self.settings.stereoBaseline * number

            # Panda3D cameras use x right, y forward and z up
            path.setMat(LMatrix4(
                *right, 0,
                *forward, 0,
                *-down, 0,
                *place, 1
            ))

        self.scene.setShaderInput(
            "brightness",
            self.settings.headlights * self.exposure
        )

        self.buffer.setActive(True)
        self.engine.renderFrame()
        self.buffer.setActive(False)

        picture = np.frombuffer(
            self.texture.getRamImageAs("BGR"),
            np.uint8
        ).reshape(self.height * 2, self.width, 3)[::-1]

        # darken the next picture if this one is too bright
        change = 130 / max(5.0, float(picture[::8, ::8].mean()))
        self.exposure *= max(0.5, min(1.5, change))
        self.exposure = max(0.08, min(1.0, self.exposure))

        noisy = picture + self.random.normal(
            0,
            self.settings.imageNoise,
            picture.shape
        ).astype(np.float32)

        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        return noisy[:self.height], noisy[self.height:]

    # turn pixels and distances into points compared to the rover
    def toPoints(self, column, row, distance):

        local = np.stack([
            (column - (self.width - 1) / 2) / self.focal * distance,
            (row - (self.height - 1) / 2) / self.focal * distance,
            distance
        ], axis=1)

        return local @ self.axes.T + self.getMount()

    # only the pictures are used here, not the true distances
    def scan(self):

        mount = self.getMount()

        if self.failed:
            return Scan(np.empty((0, 3)), mount, 0.0)

        left, right = self.takePictures()
        self.picture = left

        grayLeft = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        grayRight = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        shift = self.matcher.compute(
            grayLeft,
            grayRight
        ).astype(np.float32) / 16

        # flat dark areas give random matches, so they are removed
        detail = cv2.blur(np.abs(cv2.Laplacian(
            cv2.GaussianBlur(grayLeft, (0, 0), 1.2),
            cv2.CV_32F
        )), (9, 9))

        shift[detail < 0.9] = -1

        nearest = self.focal * self.settings.stereoBaseline
        shift[shift < nearest / self.settings.cameraRange] = -1

        # distances are smeared where a near object covers a far one
        square = np.ones((9, 9), np.uint8)
        jump = cv2.dilate(shift, square) - cv2.erode(shift, square)
        shift[jump > 2 + shift * 0.12] = -1

        # every fifth pixel is enough for the map
        row, column = np.mgrid[2:self.height:5, 2:self.width:5]
        row, column = row.ravel(), column.ravel()
        value = shift[row, column]
        good = value > 0

        points = self.toPoints(
            column[good],
            row[good],
            nearest / value[good]
        )

        return Scan(
            self.removeLonely(points),
            mount,
            good.mean(),
            self.getFeatures(grayLeft, shift)
        )

    # a wrong distance usually leaves one point floating by itself
    def removeLonely(self, points):

        if len(points) == 0:
            return points

        index = np.floor(points / 0.3).astype(np.int64) + 1024
        keys = (index[:, 0] << 24) | (index[:, 1] << 12) | index[:, 2]

        _, group, count = np.unique(
            keys,
            return_inverse=True,
            return_counts=True
        )

        return points[count[group] >= 4]

    # corners that can be recognized again in later pictures
    def getFeatures(self, gray, shift):

        corners, codes = self.detector.detectAndCompute(gray, None)

        if codes is None:
            return None

        pixels = np.array([corner.pt for corner in corners])
        value = shift[
            pixels[:, 1].astype(int),
            pixels[:, 0].astype(int)
        ]
        good = value > 0

        if good.sum() < 10:
            return None

        return (
            self.toPoints(
                pixels[good, 0],
                pixels[good, 1],
                self.focal * self.settings.stereoBaseline / value[good]
            ),
            codes[good],
            pixels[good]
        )
