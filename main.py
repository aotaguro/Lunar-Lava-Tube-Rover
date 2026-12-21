import argparse

from panda3d.core import Filename, loadPrcFileData

from sim.caves import CAVE_NAMES, CAVES
from sim.settings import Settings
from sim.simulation import Simulation
from sim.world import World


# make one run with the chosen cave and sensor
def createSimulation(options, window=None):

    return Simulation(
        World(options["cave"]),
        Settings(
            sensor=options["sensor"],
            poseMode=options["pose"],
            headlights=options["headlights"]
        ),
        options["seed"],
        window=window
    )


# read options from the command line, everything has a default
def getOptions():

    parser = argparse.ArgumentParser(
        description="Lunar lava tube rover with 3D SLAM"
    )

    parser.add_argument(
        "--cave",
        choices=["lunar_tube"] + list(CAVES),
        default="lunar_tube"
    )
    parser.add_argument(
        "--sensor",
        choices=["lidar", "camera"],
        default="lidar"
    )
    parser.add_argument(
        "--pose",
        choices=["slam", "slam_no_loops", "odometry", "perfect"],
        default="slam"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument(
        "--headlights",
        type=float,
        default=1.0,
        help="1 is full brightness and 0 is off, only the camera needs them"
    )
    parser.add_argument(
        "--screenshot",
        metavar="FILE",
        help="save one picture without opening a window"
    )
    parser.add_argument(
        "--at",
        type=float,
        default=120.0,
        help="mission time of the screenshot in seconds"
    )

    options = vars(parser.parse_args())
    options["caves"] = CAVE_NAMES

    return options


# drive to the chosen time, then save what the window would show
def saveScreenshot(viewer, options):

    simulation = viewer.simulation

    while simulation.time < options["at"] and not simulation.isDone():
        simulation.step()

    # the first frames only move the view and the legs into place
    for _ in range(3):
        viewer.draw(5.0, full=True)
        viewer.graphicsEngine.renderFrame()

    viewer.win.saveScreenshot(
        Filename.fromOsSpecific(options["screenshot"])
    )


def main():

    options = getOptions()

    for line in [
        "window-title Lunar Lava Tube Rover",
        "win-size 1600 900",
        "framebuffer-multisample 1",
        "multisamples 4",
        "audio-library-name null"
    ]:
        loadPrcFileData("", line)

    if options["screenshot"]:
        loadPrcFileData("", "window-type offscreen")

    # the window settings above must be loaded before this import
    from sim.view import Viewer

    viewer = Viewer(createSimulation, options)

    if options["screenshot"]:
        saveScreenshot(viewer, options)
    else:
        viewer.run()


if __name__ == "__main__":
    main()
