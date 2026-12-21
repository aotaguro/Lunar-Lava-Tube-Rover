import math

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomPoints,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    Shader
)

from sim.rover import getRotation


# cave light for the main picture: two headlights and a little extra light
# that a real cave would not have, so the viewer can see the rover
CAVE_SHADER = Shader.make(
    Shader.SL_GLSL,
    """
    #version 150
    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;
    in vec4 p3d_Vertex;
    in vec3 p3d_Normal;
    in vec2 p3d_MultiTexCoord0;
    out vec3 place;
    out vec3 normal;
    out vec2 picture;

    void main() {
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
        place = (p3d_ModelMatrix * p3d_Vertex).xyz;
        normal = mat3(p3d_ModelMatrix) * p3d_Normal;
        picture = p3d_MultiTexCoord0;
    }
    """,
    """
    #version 150
    uniform sampler2D p3d_Texture0;
    uniform vec3 lampLeft;
    uniform vec3 lampRight;
    uniform vec3 aim;
    uniform vec3 eye;
    uniform float brightness;
    in vec3 place;
    in vec3 normal;
    in vec2 picture;
    out vec4 color;

    float getLight(vec3 lamp) {
        vec3 path = place - lamp;
        float distance = length(path);
        vec3 direction = path / distance;
        float cone = smoothstep(0.55, 0.9, dot(direction, aim));
        return cone * abs(dot(normalize(normal), direction))
             * 26.0 / (3.0 + distance * distance);
    }

    void main() {
        vec3 rock = texture(p3d_Texture0, picture).rgb;
        vec3 toEye = eye - place;
        float far = length(toEye);
        float fill = 0.10 + 0.9 * abs(dot(normalize(normal), toEye / far))
                   / (1.0 + far * far * 0.03);
        vec3 lamps = vec3(1.0, 0.94, 0.82)
                   * (getLight(lampLeft) + getLight(lampRight)) * brightness;
        vec3 seen = rock * (lamps + fill * vec3(0.34, 0.38, 0.46));
        color = vec4(pow(seen / (1.0 + seen * 0.5), vec3(0.7)), 1.0);
    }
    """
)


# geometry with one color per point, made directly from arrays
def createColorGeom(points, colors, triangles=None):

    data = GeomVertexData("map", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    data.uncleanSetNumRows(len(points))

    packed = np.empty(len(points), [("place", "<f4", 3), ("color", "u1", 4)])
    packed["place"] = points
    packed["color"][:, :3] = np.clip(colors * 255, 0, 255)
    packed["color"][:, 3] = 255
    memoryview(data.modifyArray(0)).cast("B")[:] = packed.tobytes()

    if triangles is None:

        primitive = GeomPoints(Geom.UHStatic)
        primitive.addNextVertices(len(points))

    else:

        primitive = GeomTriangles(Geom.UHStatic)
        primitive.setIndexType(Geom.NTUint32)
        indices = primitive.modifyVertices()
        indices.uncleanSetNumRows(triangles.size)
        memoryview(indices).cast("B")[:] = (
            triangles.astype(np.uint32).tobytes()
        )

    geom = Geom(data)
    geom.addPrimitive(primitive)

    return geom


# one shaded box for every voxel, without the bottom that nobody sees
def createBoxes(middles, size, colors):

    faces = [
        ([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], 1.0),
        ([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], 0.62),
        ([(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)], 0.55),
        ([(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)], 0.75),
        ([(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], 0.82)
    ]

    corners = np.array([corner for face, _ in faces for corner in face])
    shade = np.repeat([light for _, light in faces], 4)

    points = middles[:, None, :] + corners * size * 0.48
    pointColors = colors[:, None, :] * shade[None, :, None]

    first = np.arange(len(middles) * len(faces)) * 4
    triangles = np.stack(
        [first, first + 1, first + 2, first, first + 2, first + 3],
        axis=1
    )

    return createColorGeom(
        points.reshape(-1, 3),
        pointColors.reshape(-1, 3),
        triangles
    )


# simple colored box
def createBox(parent, size, color):

    node = GeomNode("box")
    node.addGeom(createBoxes(
        np.zeros((1, 3)),
        np.array(size) / 0.96,
        np.array([color], float)
    ))
    path = parent.attachNewNode(node)
    path.setTwoSided(True)

    return path


# round part lying along the y axis, used for wheels and the lidar
def createWheel(parent, radius, width, color, parts=20):

    angles = np.linspace(0, 2 * math.pi, parts + 1)
    points, colors, triangles = [], [], []

    for number, (a, b) in enumerate(zip(angles, angles[1:])):

        first = len(points)
        x0, z0 = math.cos(a) * radius, math.sin(a) * radius
        x1, z1 = math.cos(b) * radius, math.sin(b) * radius

        # light and dark parts show that the wheel is turning
        shade = np.array(color) * (1.3 if number % 4 < 2 else 0.7)

        points += [
            (x0, -width / 2, z0), (x1, -width / 2, z1),
            (x1, width / 2, z1), (x0, width / 2, z0),
            (0, -width / 2, 0), (0, width / 2, 0)
        ]
        colors += [shade] * 4 + [np.array(color) * 1.6] * 2
        triangles += [
            (first, first + 1, first + 2), (first, first + 2, first + 3),
            (first, first + 1, first + 4), (first + 2, first + 3, first + 5)
        ]

    node = GeomNode("wheel")
    node.addGeom(createColorGeom(
        np.array(points),
        np.array(colors),
        np.array(triangles)
    ))
    path = parent.attachNewNode(node)
    path.setTwoSided(True)

    return path


# rover with four legs that move between the wide and the compact stance
class RoverModel:

    WHEEL = 0.25

    def __init__(self, parent):

        self.root = parent.attachNewNode("Rover")

        # drawn width, length and height, they change slowly
        # so the legs do not jump
        self.size = None

        self.body = self.root.attachNewNode("body")
        createBox(self.body, (1.5, 0.75, 0.36), (0.82, 0.83, 0.86))
        createBox(self.body, (1.3, 0.79, 0.12), (0.95, 0.62, 0.15))

        panel = createBox(self.body, (1.2, 0.7, 0.04), (0.12, 0.2, 0.45))
        panel.setPos(-0.12, 0, 0.21)

        mast = createBox(self.body, (0.1, 0.1, 0.35), (0.5, 0.52, 0.55))
        mast.setPos(0.6, 0, 0.34)

        lidar = createWheel(self.body, 0.14, 0.16, (0.15, 0.16, 0.2))
        lidar.setP(90)
        lidar.setPos(0.6, 0, 0.58)

        for side in (-1, 1):

            lamp = createBox(self.body, (0.06, 0.16, 0.1), (1, 0.97, 0.8))
            lamp.setPos(0.78, side * 0.26, 0.02)

            lens = createBox(self.body, (0.08, 0.08, 0.08), (0.1, 0.1, 0.12))
            lens.setPos(0.68, side * 0.2, 0.28)

        self.legs = []

        for _ in range(4):

            self.legs.append((
                createBox(self.root, (1, 0.1, 0.1), (0.62, 0.64, 0.68)),
                createBox(self.root, (1, 0.08, 0.08), (0.72, 0.74, 0.78)),
                createWheel(self.root, self.WHEEL, 0.18, (0.28, 0.28, 0.3))
            ))

    # stretch a box so it reaches from one point to another
    def setBeam(self, beam, start, end):

        path = end - start
        flat = math.hypot(path[0], path[1])

        beam.setPos(*((start + end) / 2))
        beam.setHpr(
            math.degrees(math.atan2(path[1], path[0])),
            0,
            -math.degrees(math.atan2(path[2], flat))
        )
        beam.setSx(max(0.01, np.linalg.norm(path)))

    def update(self, rover, dt):

        target = np.array([
            rover.stance.width,
            rover.stance.length,
            rover.stance.height
        ])

        if self.size is None:
            self.size = target

        self.size = self.size + (target - self.size) * min(1, dt * 4)
        width, length, height = self.size

        rotation, position = rover.getTruePose()
        heading = math.degrees(rover.yaw)

        middle = position + rotation @ np.array([0, 0, height - 0.42])
        self.body.setPos(*middle)
        self.body.setHpr(
            heading,
            math.degrees(rover.roll),
            -math.degrees(rover.pitch)
        )

        for number, (a, b) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):

            upper, lower, wheel = self.legs[number]

            flat = getRotation(rover.yaw) @ np.array([
                a * (length / 2 - 0.25),
                b * (width / 2 - 0.12),
                0
            ])
            center = np.array([
                position[0] + flat[0],
                position[1] + flat[1],
                rover.wheels[number] + self.WHEEL
            ])
            hip = middle + rotation @ np.array([a * 0.6, b * 0.36, -0.05])

            # the knee points outward and up, like an insect leg
            knee = hip * 0.45 + center * 0.55 + rotation @ np.array(
                [a * 0.12, b * 0.1, 0.28]
            )

            self.setBeam(upper, hip, knee)
            self.setBeam(lower, knee, center)

            wheel.setPos(*center)
            wheel.setHpr(
                heading,
                0,
                math.degrees(rover.distanceDriven / self.WHEEL) % 360
            )
