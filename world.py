import math
import os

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
    GeomVertexWriter,
    Loader,
    NodePath,
    Point3,
    Vec3
)

from caves import getCaveWalls


# walls that close the two open ends of the lava tube model
# without them beams and the rover can leave the cave
LUNAR_TUBE_CAPS = [
    ((-14, -8), (11, -8)),
    ((60, 130), (91, 130))
]


# true cave, only for making sensor readings, stopping the body and scoring
class World:

    def __init__(self, render, caveName="lunar_tube"):

        self.render = render
        self.caveName = caveName

        # the whole simulation is 2D at this height
        self.sensorHeight = -1.2

        # create physics world, only used for ray tests
        self.world = BulletWorld()

        # load cave
        if caveName == "lunar_tube":

            self.lavaTube = self.loadTube()
            walls = LUNAR_TUBE_CAPS

        else:

            self.lavaTube = NodePath("Cave")
            walls = getCaveWalls(caveName)

        self.lavaTube.reparentTo(self.render)

        wallPath = self.render.attachNewNode(self.createWallNode(walls))
        wallPath.setTwoSided(True)
        wallPath.setColorScale(0.45, 0.42, 0.4, 1)
        wallPath.wrtReparentTo(self.lavaTube)

        # create cave collision
        self.createCollisionMesh()

    def loadTube(self):

        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "assets",
            "lunarTube.glb"
        )

        model = Loader.getGlobalPtr().loadSync(
            Filename.fromOsSpecific(path)
        )

        if model is None:
            raise RuntimeError("Could not load " + path)

        tube = NodePath(model)
        tube.setScale(3)
        tube.setHpr(0, 90, 0)

        return tube

    # turn 2D wall lines into tall vertical walls
    def createWallNode(self, walls, bottom=-10, top=8):

        data = GeomVertexData(
            "walls",
            GeomVertexFormat.getV3n3(),
            Geom.UHStatic
        )

        vertex = GeomVertexWriter(data, "vertex")
        normal = GeomVertexWriter(data, "normal")
        triangles = GeomTriangles(Geom.UHStatic)

        for i, ((x0, y0), (x1, y1)) in enumerate(walls):

            direction = Vec3(y1 - y0, x0 - x1, 0)
            direction.normalize()

            for x, y, z in [
                (x0, y0, bottom),
                (x1, y1, bottom),
                (x1, y1, top),
                (x0, y0, top)
            ]:
                vertex.addData3(x, y, z)
                normal.addData3(direction)

            first = i * 4
            triangles.addVertices(first, first + 1, first + 2)
            triangles.addVertices(first, first + 2, first + 3)

        geom = Geom(data)
        geom.addPrimitive(triangles)

        node = GeomNode("Walls")
        node.addGeom(geom)

        return node

    # create collision from the transformed cave model
    def createCollisionMesh(self):

        collisionModel = self.lavaTube.copyTo(self.render)
        collisionModel.flattenStrong()

        mesh = BulletTriangleMesh()
        self.wallSegments = []

        for geomNodePath in collisionModel.findAllMatches("**/+GeomNode"):

            geomNode = geomNodePath.node()

            for i in range(geomNode.getNumGeoms()):

                geom = geomNode.getGeom(i)
                mesh.addGeom(geom)
                self.wallSegments += self.sliceGeom(geom)

        collisionModel.removeNode()

        if not self.wallSegments:
            raise RuntimeError("No cave geometry was found for Bullet collision")

        body = BulletRigidBodyNode("LavaTube")
        body.addShape(BulletTriangleMeshShape(mesh, dynamic=False))

        self.collisionPath = self.render.attachNewNode(body)
        self.world.attachRigidBody(body)

    # cut every triangle at sensor height, this gives the true 2D walls
    def sliceGeom(self, geom):

        geom = geom.decompose()
        reader = GeomVertexReader(geom.getVertexData(), "vertex")
        points = []

        while not reader.isAtEnd():
            points.append(tuple(reader.getData3()))

        height = self.sensorHeight
        segments = []

        for primitive in geom.getPrimitives():

            for i in range(primitive.getNumPrimitives()):

                start = primitive.getPrimitiveStart(i)
                corners = [
                    points[primitive.getVertex(start + j)]
                    for j in range(3)
                ]

                crossing = []

                for a, b in zip(corners, corners[1:] + corners[:1]):

                    if (a[2] < height) == (b[2] < height):
                        continue

                    part = (height - a[2]) / (b[2] - a[2])

                    crossing.append((
                        a[0] + part * (b[0] - a[0]),
                        a[1] + part * (b[1] - a[1])
                    ))

                if len(crossing) == 2:
                    segments.append(tuple(crossing))

        return segments

    # smallest box around the cave, with enough space around it
    # that a map bent by odometry drift still fits
    def getBounds(self, margin=15):

        xs = [point[0] for wall in self.wallSegments for point in wall]
        ys = [point[1] for wall in self.wallSegments for point in wall]

        return (
            min(xs) - margin,
            min(ys) - margin,
            max(xs) + margin,
            max(ys) + margin
        )

    # check the outline and diagonals of the rover body against the true cave
    # this is a physical contact, not something the rover can plan with
    def isBodyTouchingWall(self, x, y, heading, width, length):

        corners = []

        for forward, side in [(1, 1), (1, -1), (-1, -1), (-1, 1)]:

            forward *= length / 2
            side *= width / 2

            corners.append(Point3(
                x + math.cos(heading) * forward - math.sin(heading) * side,
                y + math.sin(heading) * forward + math.cos(heading) * side,
                self.sensorHeight
            ))

        for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]:

            if self.world.rayTestClosest(corners[a], corners[b]).hasHit():
                return True

        return False

    def getWorld(self):

        return self.world

    def getTube(self):

        return self.lavaTube
