import math
import unittest

from panda3d.core import NodePath

from caves import CAVE_NAMES
from ground_truth import GroundTruth
from metrics import scoreMap
from occupancy_grid import OccupancyGrid
from settings import Settings
from simulation import Simulation
from world import World


def createWorld(name):

    return World(NodePath("render"), name)


class SimulationTests(unittest.TestCase):

    # every cave must be closed and big enough to start in
    def testCavesAreClosed(self):

        for name in CAVE_NAMES:

            truth = GroundTruth(createWorld(name), Settings())
            self.assertGreater(len(truth.reachable), 1000, name)

    # a wrong wall cell must be fixed by later scans
    def testMapCanFixMistakes(self):

        grid = OccupancyGrid((-5, -5, 5, 5), 0.5)
        cell = grid.worldToGrid(1, 1)

        grid.addEvidence(cell, grid.hitStep)
        self.assertEqual(grid.getGrid()[cell[1]][cell[0]], 1)

        for _ in range(5):
            grid.addEvidence(cell, grid.missStep)

        self.assertEqual(grid.getGrid()[cell[1]][cell[0]], 0)

    # no cell under the rover may be unknown at a safe position
    def testSafeCellsCoverWholeRover(self):

        settings = Settings()
        grid = OccupancyGrid((-10, -10, 10, 10), settings.cellSize)

        for x in range(5, 30):
            for y in range(5, 30):
                grid.addEvidence((x, y), grid.missStep)

        safeCells = grid.getSafeCells(settings.getPlanningRadius())
        self.assertTrue(safeCells)

        for cell in safeCells:

            x, y = grid.gridToWorld(*cell)
            self.assertEqual(
                grid.countUnsafeCells(x, y, settings.getBodyRadius()),
                0
            )

    # scan matching must pull a wrong pose back to the true pose
    def testScanMatchingFixesPose(self):

        # drive a little first so there is a map to match against
        simulation = Simulation(
            createWorld("branches"),
            Settings(timeLimit=8),
            seed=3
        )
        simulation.run()

        estimator = simulation.active.estimator
        trueX, trueY, trueHeading = simulation.rover.getTruePose()

        # 60 percent wheel slip moves the pose by 0.24 m between two scans
        estimator.pose = (
            trueX + 0.2,
            trueY - 0.15,
            trueHeading + math.radians(1)
        )
        estimator.correct(simulation.lidar.scan())

        x, y, heading = estimator.getPose()

        self.assertLess(math.hypot(x - trueX, y - trueY), 0.1)
        self.assertLess(abs(heading - trueHeading), math.radians(0.5))

    # the true pose may only reach the rover software in the perfect mode
    def testPoseErrorOrder(self):

        world = createWorld("branches")
        errors = {}

        for mode in ["perfect", "scan_matching", "odometry"]:

            simulation = Simulation(world, Settings(poseMode=mode), seed=1)
            simulation.run()
            errors[mode] = max(row[2] for row in simulation.trace)

        self.assertEqual(errors["perfect"], 0)
        self.assertLess(errors["scan_matching"], errors["odometry"])

    # the same seed gives the same run and another seed does not
    def testSeeds(self):

        world = createWorld("straight")

        def getTrace(seed):
            simulation = Simulation(world, Settings(), seed)
            simulation.run()
            return simulation.trace

        self.assertEqual(getTrace(5), getTrace(5))
        self.assertNotEqual(getTrace(5), getTrace(6))

    # with no noise and a perfect pose almost everything must be mapped
    def testPerfectRun(self):

        world = createWorld("dead_ends")
        settings = Settings(
            poseMode="perfect",
            rangeNoise=0.0,
            dropoutChance=0.0
        )

        simulation = Simulation(world, settings)
        simulation.run()

        scores = scoreMap(
            simulation.active.map,
            GroundTruth(world, settings)
        )

        self.assertTrue(simulation.active.finished)
        self.assertEqual(simulation.collisions, 0)
        self.assertGreater(scores["percent_mapped"], 98)
        self.assertGreater(scores["precision_1cell"], 0.98)

    # few rays leave gaps beside the rover, it must turn instead of giving up
    def testFewRaysStillLeavesStart(self):

        world = createWorld("straight")

        for seed in range(5):

            simulation = Simulation(
                world,
                Settings(numRays=36, timeLimit=60),
                seed
            )
            simulation.run()
            self.assertGreater(simulation.rover.distanceDriven, 5)

    # a dead sensor stops the rover, or switches it to the backup
    def testSensorFailure(self):

        world = createWorld("straight")

        for useBackup, text in [
            (False, "stopped, no sensor"),
            (True, "switched to backup sensor")
        ]:

            simulation = Simulation(world, Settings(
                lidarOutage=(5, 1000),
                useBackupSensor=useBackup,
                timeLimit=20
            ))
            simulation.run()

            self.assertIn(
                text,
                [event[1] for event in simulation.active.events]
            )

    # heavy wheel slip must be noticed
    def testSlipIsNoticed(self):

        simulation = Simulation(
            createWorld("branches"),
            Settings(slipEvent=(8, 10), timeLimit=25)
        )
        simulation.run()

        self.assertIn(
            "slip detected, slowing down",
            [event[1] for event in simulation.active.events]
        )


if __name__ == "__main__":

    unittest.main()
