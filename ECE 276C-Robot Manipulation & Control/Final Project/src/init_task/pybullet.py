import pybullet as p
import numpy as np
from Pathes import P

client_id = p.connect(p.DIRECT)
if client_id < 0:
    raise RuntimeError("Could not connect to PyBullet")
G = 9.81
gravity = np.array([0.0, 0.0, -G])
FREQ = 240.0
DT = 1.0 / FREQ
p.resetSimulation()
p.setGravity(0, 0, -G)
p.setTimeStep(DT)
p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=200)
ground_body = p.loadURDF(
    str(P.asset_dir / "ground_plane.urdf"),
    useFixedBase=True,
)