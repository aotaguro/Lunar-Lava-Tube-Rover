import math
import os

import numpy as np
from panda3d.bullet import (
    BulletRigidBodyNode,
    BulletTriangleMesh,
    BulletTriangleMeshShape,
    BulletWorld
)
from panda3d.core import (
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexReader,
    Loader,
    NodePath,
    Point3,
    SamplerState,
    Texture
)

from sim.caves import getHeights, getNoise


ASSETS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets"
)

# walls that close the two open ends of the lava tube model
# without them beams and the rover can leave the cave
TUBE_CAPS = [
    ((-16, -8), (13, -8)),
    ((58, 130), (93, 130))
]


# turn arrays of points into something Panda3D can draw
def createGeom(points, normals, texture, triangles):

    data = GeomVertexData("mesh", GeomVertexFormat.getV3n3t2(), Geom.UHStatic)
    data.uncleanSetNumRows(len(points))

    packed = np.hstack([points, normals, texture]).astype(np.float32)
    memoryview(data.modifyArray(0)).cast("B")[:] = packed.tobytes()

    primitive = GeomTriangles(Geom.UHStatic)
    primitive.setIndexType(Geom.NTUint32)

    indices = primitive.modifyVertices()
    indices.uncleanSetNumRows(triangles.size)
    memoryview(indices).cast("B")[:] = triangles.astype(np.uint32).tobytes()

    geom = Geom(data)
    geom.addPrimitive(primitive)

    return geom


def createNode(name, geom):

    node = GeomNode(name)
    node.addGeom(geom)

    return NodePath(node)


# gray rock picture, the spots give the camera something to track
def createRockTexture(size=512):

    x, y = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")

    picture = np.zeros((size, size))

    # noise sizes divide the table so the picture repeats without a seam
    for scale, strength in [(64, 0.25), (16, 0.3), (8, 0.35)]:
        table = getNoise(x % size, y % size, scale, scale)
        picture += strength * table

    picture = np.clip(0.55 + 0.45 * picture, 0.05, 1)
    pixels = (np.dstack([picture * 0.95, picture * 0.98, picture]) * 255)

    texture = Texture("rock")
    texture.setup2dTexture(size, size, Texture.TUnsignedByte, Texture.FRgb)
    texture.setRamImage(pixels.astype(np.uint8).tobytes())
    texture.setMinfilter(SamplerState.FTLinearMipmapLinear)
    texture.setAnisotropicDegree(4)

    return texture


# true cave, only for making sensor readings, holding up the rover and scoring
class World:

    def __init__(self, caveName="lunar_tube"):

        self.caveName = caveName

        # everything that can be drawn hangs under this node
        self.cave = NodePath("Cave")

        # one cave is a model file, the others are made by code
        if caveName == "lunar_tube":
            self.loadTube()
        else:
            self.createCave()

        self.createCollisionMesh()

    # load the lava tube model and close both ends
    def loadTube(self):

        path = os.path.join(ASSETS, "lunarTube.glb")
        model = Loader.getGlobalPtr().loadSync(Filename.fromOsSpecific(path))

        if model is None:
            raise RuntimeError("Could not load " + path)

        tube = NodePath(model)
        tube.setScale(3)
        tube.setHpr(0, 90, 0)
        tube.reparentTo(self.cave)
        tube.flattenStrong()
        tube.setTwoSided(True)

        for (x0, y0), (x1, y1) in TUBE_CAPS:

            points = np.array([
                (x0, y0, -12), (x1, y1, -12), (x1, y1, 10), (x0, y0, 10)
            ], float)

            cap = createNode("Cap", createGeom(
                points,
                np.tile([0.0, 1.0 if y0 < 0 else -1.0, 0.0], (4, 1)),
                points[:, [0, 2]] / 4,
                np.array([0, 1, 2, 0, 2, 3])
            ))
            cap.setTwoSided(True)
            cap.setTexture(createRockTexture())
            cap.reparentTo(self.cave)

    # build the floor and ceiling of a generated cave
    def createCave(self):

        xs, ys, floor, ceiling, depth = getHeights(self.caveName)
        x, y = np.meshgrid(xs, ys, indexing="ij")
        numbers = np.arange(x.size).reshape(x.shape)

        # keep squares with at least one corner inside the cave
        inside = depth > 0
        keep = (
            inside[:-1, :-1] | inside[1:, :-1] |
            inside[:-1, 1:] | inside[1:, 1:]
        )

        a = numbers[:-1, :-1][keep]
        b = numbers[1:, :-1][keep]
        c = numbers[1:, 1:][keep]
        d = numbers[:-1, 1:][keep]
        triangles = np.stack([a, b, c, a, c, d], axis=1)

        texture = createRockTexture()

        for name, height, side in [("Floor", floor, 1), ("Ceiling", ceiling, -1)]:

            slopeX, slopeY = np.gradient(height, xs, ys)
            normals = np.stack(
                [-slopeX, -slopeY, np.ones_like(height)],
                axis=-1
            ) * side
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

            # adding the height keeps the picture from stretching on walls
            picture = np.stack([x + height * 0.7, y + height * 0.7], axis=-1) / 5

            node = createNode(name, createGeom(
                np.stack([x, y, height], axis=-1).reshape(-1, 3),
                normals.reshape(-1, 3),
                picture.reshape(-1, 2),
                triangles
            ))
            node.setTwoSided(True)
            node.setTexture(texture)
            node.reparentTo(self.cave)

    # give Bullet every triangle and keep a copy for scoring
    def createCollisionMesh(self):

        mesh = BulletTriangleMesh()
        triangles = []

        for path in self.cave.findAllMatches("**/+GeomNode"):

            matrix = path.getMat(self.cave)

            for geom in path.node().getGeoms():

                geom = geom.decompose()
                geom.transformVertices(matrix)
                mesh.addGeom(geom)
                triangles.append(self.readTriangles(geom))

        self.triangles = np.concatenate(triangles)

        self.bullet = BulletWorld()
        body = BulletRigidBodyNode("Cave")
        body.addShape(BulletTriangleMeshShape(mesh, dynamic=False))
        self.bullet.attachRigidBody(body)

    def readTriangles(self, geom):

        reader = GeomVertexReader(geom.getVertexData(), "vertex")
        points = np.array([
            tuple(reader.getData3())
            for _ in range(geom.getVertexData().getNumRows())
        ])

        return np.concatenate([
            points[np.array(primitive.getVertexList())].reshape(-1, 3, 3)
            for primitive in geom.getPrimitives()
        ])

    # smallest box around the cave, with enough space around it
    # that a map bent by odometry drift still fits
    def getBounds(self, margin=12):

        corners = self.triangles.reshape(-1, 3)
        space = np.array([margin, margin, 3])

        return corners.min(axis=0) - space, corners.max(axis=0) + space

    # distance along every ray, infinity if nothing was hit
    def castRays(self, start, directions, maxRange):

        begin = Point3(*start)
        ends = (np.asarray(start) + directions * maxRange).tolist()
        test = self.bullet.rayTestClosest
        distances = np.full(len(ends), np.inf)

        for i, end in enumerate(ends):

            result = test(begin, Point3(*end))

            if result.hasHit():
                distances[i] = result.getHitFraction() * maxRange

        return distances

    def isLineBlocked(self, start, end):

        return self.bullet.rayTestClosest(
            Point3(*start),
            Point3(*end)
        ).hasHit()

    # floor height under a point, None if there is no floor below it
    def getFloor(self, x, y, z, depth=12):

        result = self.bullet.rayTestClosest(
            Point3(x, y, z),
            Point3(x, y, z - depth)
        )

        return result.getHitPos().z if result.hasHit() else None

    # lowest and highest surface of the cave above one spot on the map
    def getFloorAndCeiling(self, x, y):

        result = self.bullet.rayTestAll(
            Point3(x, y, 40),
            Point3(x, y, -40)
        )

        if not result.hasHits():
            return math.nan, math.nan

        heights = [hit.getHitPos().z for hit in result.getHits()]

        return min(heights), max(heights)
