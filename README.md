# Lunar Lava Tube Rover

A 3D simulation of a legged rover that explores an unknown cave by itself. It drives on the
real cave floor, scans in 3D, builds a 3D map, marks safe ground and hazards, and works out its
own position (SLAM) from noisy sensors.

![Rover in the long tube with its 3D map](results/screenshots/lidar_long_tube.png)

## Running it

```
pip install -r requirements.txt
python main.py                                    # long tube with 3D LiDAR
python main.py --sensor camera --cave branches    # stereo camera only, no LiDAR
python main.py --cave hazards --seed 3 --speed 4
```

| Key | Action |
|---|---|
| L / V | restart with LiDAR / with the camera |
| C | next cave |
| space, up, down | pause, faster, slower |
| R | restart |
| drag, scroll | turn and zoom the map |

Caves: `long_tube`, `straight`, `branches`, `dead_ends`, `loop`, `lookalike`, `narrow`, `hazards`,
and `gap_1.6` to `gap_4.4` for the leg test. `--pose` can be `slam`, `slam_no_loops`, `odometry` or
`perfect`. `--screenshot FILE --at 130` saves a picture without opening a window.

## Where things are

| File | What it does |
|---|---|
| `main.py` | starts the window |
| `experiments.py` | runs the missions for the paper |
| `make_figures.py` | draws the figures and `summary.csv` |
| `sim/settings.py` | every number that can be changed, and the two leg stances |
| `sim/caves.py`, `sim/world.py` | cave shapes, and the true cave used to make sensor readings |
| `sim/rover.py` | true rover motion on the ground, wheel and IMU readings with errors |
| `sim/sensors.py` | 3D LiDAR and rendered stereo camera |
| `sim/slam.py` | scan matching, pose graph and loop closure |
| `sim/visual_slam.py` | position from picture corners |
| `sim/mapping.py` | voxel map and safe / hazard ground map |
| `sim/planning.py` | frontiers, A* with rover heading, path following |
| `sim/navigator.py` | all decisions the rover makes |
| `sim/simulation.py` | one time step, and one full mission |
| `sim/scoring.py` | compares the rover's map with the true cave |
| `sim/view.py`, `sim/drawing.py` | the window |

`navigator.py` never gets the true position or the true cave. Those are only used to make
sensor readings, to move the rover and stop it at walls and drops, to score a run, and to draw the
window. The legs feel the true ground before each move, like a touch sensor, and refuse drops and
ground that is too steep or uneven, even if the map missed them. The `perfect`
pose mode is a reference and does use the true position.

## How one step works

1. The rover moves on the cave floor. Wheels slip, and more when driving uphill.
2. Noisy encoder, gyro and tilt readings predict the new position.
3. Twice per second the LiDAR or the camera makes a scan.
4. The scan is matched with the map so far, which corrects all six parts of the pose.
5. When the rover comes back to an old place, the pose graph spreads the drift over the path.
6. The scan is added to the voxel map. Every ground cell becomes unknown, safe or a hazard.
7. The rover picks a frontier and plans a path that only uses safe cells. It pulls its legs in
   if the wide stance does not fit. Paths start on one of 8 headings, so the rover first checks
   that it can turn onto the path. In a tight spot it searches for a few short moves to more
   open ground. It stops when no frontier is left within 8 m of ground it can reach, after
   checking nearby hazards again twice. If it touches something 10 times, or is stopped 60
   times over at least two minutes, without driving 1 m freely, it ends the mission as "stuck"
   and waits for help.

## Repeating the results

```
python -m unittest discover tests
python experiments.py localization --workers 8
python experiments.py camera --workers 6
python experiments.py sensor --cave long_tube     # one cave, keeps the others
python make_figures.py
```

The other parts are `sensor`, `frontier`, `sensitivity`, `failures` and `legs`. Each one writes
`results/runs_<part>.csv` with one row for every mission. Reported missions use seeds 200 to 209,
which were run once after the code was finished. The `long_tube` cave was added later and its missions
were run once too, with the same rover code. Earlier versions were tuned and debugged with other
seeds. `localization`, `sensor`, `frontier` and `camera` use three start points in every cave, and
the other parts always start at the same place. `maps_<part>.npz` holds the final maps. The camera
needs a graphics card, and pictures can differ slightly between computers.

## Limits

- **Kinematic:** the rover follows the ground and tilts, but wheel forces, dust and sinking are
  not simulated. Wheel slip is a random loss of distance.
- **Leg motion:** changing the stance takes no time or energy and joint strength is not checked.
- **Center of mass** heights in `settings.py` are assumed, and tipping is only checked sideways.
- **Sensor errors** in `settings.py` are assumed values, not from a datasheet.
- **Camera:** pictures are rendered with headlights, noise and automatic exposure. There is no
  motion blur, lens dirt or dust. A circle of 2.6 m radius where the rover starts is assumed to be safe, because
  the camera cannot see the ground right beside the rover, so it can drive itself in between
  rocks it has not seen. Camera missions are limited to 900 s instead of 1500 s because
  rendering is slow, so many of them end "out of time".
- **Caves** are much smaller than real lunar lava tubes. 1 unit is 1 m.

## Caves

All caves are made by `sim/caves.py`, so no model files are needed. They are simple generated
shapes, not copies of real lava tubes. `long_tube` is about 155 m long and 14 to 18 m wide, with
three ramps of about 11, 16 and 20 degrees. Older versions of this project used a cave model whose
source could not be found, so it was replaced.

## License

MIT, see `LICENSE`.
