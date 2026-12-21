import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.caves import CAVES
from sim.mapping import HAZARD, SAFE, UNKNOWN, classifyGround, fillGaps
from sim.planning import FreeSpace, countUnsafe, findFrontiers, findPath
from sim.rover import Rover, getAngles, getRotation
from sim.scoring import GroundTruth
from sim.sensors import Lidar, StereoCamera
from sim.settings import COMPACT, WIDE, Settings
from sim.simulation import Simulation
from sim.slam import PoseGraph, SurfaceMap, getTurn, matchScan
from sim.world import World


HAZARD_CAVE = World("hazards")


class RotationTest(unittest.TestCase):

    def testAnglesComeBack(self):

        angles = (0.7, 0.2, -0.3)
        self.assertTrue(np.allclose(
            getAngles(getRotation(*angles)),
            angles
        ))

    # positive pitch is nose up and positive roll is left side up
    def testDirections(self):

        self.assertGreater(getRotation(0, 0.2, 0)[2, 0], 0)
        self.assertGreater(getRotation(0, 0, 0.2)[2, 1], 0)


class CaveTest(unittest.TestCase):

    # no beam may leave a cave, or the rover would see outside
    def testCavesAreClosed(self):

        random = np.random.default_rng(1)

        for name in ["lunar_tube"] + list(CAVES):

            world = HAZARD_CAVE if name == "hazards" else World(name)
            floor, _ = world.getFloorAndCeiling(0, 0)

            directions = random.normal(size=(1500, 3))
            directions /= np.linalg.norm(directions, axis=1)[:, None]

            distances = world.castRays((0, 0, floor + 1.5), directions, 400)
            self.assertTrue(np.isfinite(distances).all(), name)


class RoverTest(unittest.TestCase):

    # the rover has to stand on the ground and tilt with it
    def testFollowsGround(self):

        world = World("lunar_tube")
        rover = Rover(world, Settings())
        tilts = []

        for _ in range(60):

            rover.move(0.1, 0.0)
            floor = world.getFloor(rover.x, rover.y, rover.z + 1)

            self.assertLess(abs(rover.z - floor), 0.3)
            tilts.append(abs(rover.pitch))

        self.assertGreater(max(tilts), math.radians(0.5))

    # a leg pulls back when it feels a hole
    def testStopsAtHole(self):

        rover = Rover(HAZARD_CAVE, Settings(), 2.5, 37.0)

        for _ in range(80):
            rover.move(0.1, 0.0)

        self.assertIsNone(rover.lost)
        self.assertGreater(rover.edgeStops + rover.collisions, 0)
        self.assertLess(rover.y, 42.0)


class MapTest(unittest.TestCase):

    def classify(self, floor, headroom=None, bump=None):

        empty = np.zeros_like(floor)

        return classifyGround(
            floor,
            empty + 5 if headroom is None else headroom,
            empty if bump is None else bump,
            WIDE.height,
            Settings()
        )

    def testHazardRules(self):

        flat = np.zeros((9, 9))
        self.assertTrue((self.classify(flat) == SAFE).all())

        # drop-off, low ceiling, steep slope and unseen ground
        hole = flat.copy()
        hole[4, 4] = -1
        self.assertEqual(self.classify(hole)[4, 3], HAZARD)

        low = flat + 5
        low[2, 2] = 1.0
        self.assertEqual(self.classify(flat, low)[2, 2], HAZARD)

        steep = np.arange(9)[:, None] * np.ones(9) * 0.4
        self.assertTrue((self.classify(steep) == HAZARD).all())

        unseen = flat.copy()
        unseen[6, 6] = np.nan
        self.assertEqual(self.classify(unseen)[6, 6], UNKNOWN)

    # one missing cell is filled, a wider hole has to stay unknown
    def testFillGaps(self):

        floor = np.zeros((9, 9))
        floor[2, 2] = np.nan
        floor[5:8, 5:8] = np.nan

        filled = fillGaps(floor, 0.3)

        self.assertEqual(filled[2, 2], 0)
        self.assertTrue(np.isnan(filled[6, 6]))


class SlamTest(unittest.TestCase):

    # two scans of the same room from slightly different places
    def testScanMatching(self):

        rover = Rover(HAZARD_CAVE, Settings())
        lidar = Lidar(
            rover,
            HAZARD_CAVE,
            Settings(),
            np.random.default_rng(2)
        )

        first = []

        # a few scans are needed, because one only shows thin rings
        for _ in range(5):

            rotation, position = rover.getTruePose()
            first.append(lidar.scan().points @ rotation.T + position)
            rover.move(0.3, 0.05)

        second = lidar.scan().points
        trueRotation, truePosition = rover.getTruePose()

        # start with a wrong guess
        match = matchScan(
            SurfaceMap(np.concatenate(first)),
            second,
            getRotation(rover.yaw + 0.03),
            truePosition + [0.15, -0.1, 0.05],
            np.array([0.05, 0.05, 0.05, 0.3, 0.3, 0.3])
        )

        error = np.linalg.norm(match.position - truePosition)
        turn = np.linalg.norm(getTurn(match.rotation @ trueRotation.T))

        self.assertLess(error, 0.06)
        self.assertLess(math.degrees(turn), 0.6)

    # a square drive with bent measurements is pulled straight by one loop
    def testLoopClosure(self):

        graph = PoseGraph()
        rotation, position = np.eye(3), np.zeros(3)
        graph.add(rotation, position, False)

        for _ in range(4):
            for step in range(5):

                position = position + rotation[:, 0] * 2
                turn = math.pi / 2 + 0.03 if step == 4 else 0
                rotation = rotation @ getRotation(turn)
                graph.add(rotation, position, False)

        before = np.linalg.norm(graph.positions[-1])

        graph.addEdge(0, 20, np.eye(3), np.zeros(3), np.full(6, 0.01))
        graph.optimize()

        after = np.linalg.norm(graph.positions[-1])

        self.assertGreater(before, 0.3)
        self.assertLess(after, 0.1 * before)


class PlanningTest(unittest.TestCase):

    def createSpace(self, width, stance):

        ground = np.full((30, 30), HAZARD, np.uint8)
        ground[2:12, 2:28] = SAFE
        ground[18:28, 2:28] = SAFE
        ground[12:18, 10:10 + width] = SAFE

        return FreeSpace(ground, stance, Settings(clearance=0.0))

    # the compact stance fits through a gap that stops the wide one
    def testStanceChangesPath(self):

        start, goal = (7, 6, 0), (23, 8)

        self.assertFalse(findPath(self.createSpace(4, WIDE), start, goal))

        path = findPath(self.createSpace(4, COMPACT), start, goal)
        self.assertEqual(path[-1][:2], goal)

    # reachable cells and A* have to agree, or goals are lost
    def testStepsMatchPath(self):

        space = self.createSpace(6, WIDE)
        start = (7, 6, 0)
        steps = space.getSteps(start)

        for goal in [(23, 8), (7, 20), (14, 12), (14, 2), (1, 1)]:

            self.assertEqual(
                steps[goal] >= 0,
                bool(findPath(space, start, goal)) or goal == start[:2]
            )

    def testLongFrontierIsSplit(self):

        edges = np.zeros((40, 40), bool)
        edges[5, 5:35] = True

        frontiers = findFrontiers(edges, 2, 5)
        self.assertGreater(len(frontiers), 2)


class CameraTest(unittest.TestCase):

    # distances from the two pictures have to agree with the real cave
    def testStereoDistance(self):

        settings = Settings(sensor="camera")
        rover = Rover(HAZARD_CAVE, settings)
        camera = StereoCamera(
            rover,
            HAZARD_CAVE,
            settings,
            np.random.default_rng(3)
        )

        for _ in range(3):
            scan = camera.scan()

        camera.close()

        rotation, position = rover.getTruePose()
        lines = scan.points - scan.start
        length = np.linalg.norm(lines, axis=1)

        real = HAZARD_CAVE.castRays(
            rotation @ scan.start + position,
            (lines / length[:, None]) @ rotation.T,
            30
        )

        self.assertGreater(len(length), 1000)
        self.assertLess(np.median(np.abs(length - real)), 0.08)

    # nothing can be seen when the headlights are off
    def testDarkness(self):

        settings = Settings(sensor="camera", headlights=0.0)
        camera = StereoCamera(
            Rover(HAZARD_CAVE, settings),
            HAZARD_CAVE,
            settings,
            np.random.default_rng(3)
        )
        scan = camera.scan()
        camera.close()

        self.assertLess(scan.returned, 0.05)


class MissionTest(unittest.TestCase):

    def run60(self, seed):

        simulation = Simulation(HAZARD_CAVE, Settings(timeLimit=60), seed)
        simulation.run()

        return simulation

    # the same seed must always give the same run
    def testRepeatable(self):

        self.assertEqual(self.run60(5).trace, self.run60(5).trace)

    # the navigation code must never see the true pose or the true cave
    def testNavigatorHasNoTruth(self):

        navigator = self.run60(6).navigator

        for name, value in vars(navigator).items():
            self.assertNotIsInstance(value, (Rover, World), name)

        for name, value in vars(navigator.estimator).items():
            self.assertNotIsInstance(value, (Rover, World), name)

    # full mission with every hazard
    def testHazardMission(self):

        simulation = Simulation(HAZARD_CAVE, Settings(), 1001)
        simulation.run()

        navigator = simulation.navigator
        scores = GroundTruth(
            HAZARD_CAVE,
            simulation.settings
        ).score(navigator)

        self.assertTrue(navigator.finished)
        self.assertIsNone(simulation.rover.lost)
        self.assertGreater(scores["mapped"], 0.95)

        for hazard in scores["hazards"]:
            self.assertGreater(hazard["found"], 0.5, hazard)


# cells under the rover that are unknown are never safe
class FootprintTest(unittest.TestCase):

    def testUnknownIsUnsafe(self):

        voxelMap = GroundTruth(HAZARD_CAVE, Settings()).map
        ground = np.zeros(voxelMap.shape[:2], np.uint8)

        self.assertGreater(
            countUnsafe(0, 0, 0.3, WIDE, ground, voxelMap),
            countUnsafe(0, 0, 0.3, COMPACT, ground, voxelMap) - 1
        )
        ground[:] = SAFE
        self.assertEqual(countUnsafe(0, 0, 0.3, WIDE, ground, voxelMap), 0)


if __name__ == "__main__":
    unittest.main()
