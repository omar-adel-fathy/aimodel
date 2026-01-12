import pybullet as p
import pybullet_data
import numpy as np
import time

class PhysicsSim:
    def __init__(self, gui=False):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.dt = 1./240.

        # Load plane and box
        self.plane_id = p.loadURDF("plane.urdf")

        # Create a box (walls) to keep spheres inside
        # We'll simulate a 4x4x4 box
        self.box_half_extents = [2, 2, 2]
        col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=self.box_half_extents)
        # We don't want a solid box, we want walls. But for simplicity, let's just use
        # a large plane and maybe invisible walls or just let them bounce on the floor.
        # Actually, for "bouncing in a box", let's create 4 walls.

        self.objects = []

    def create_scene(self, num_spheres=5):
        # Reset
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")

        # Add walls
        wall_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.1, 2, 1])
        wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 2, 1])
        # x- wall
        p.createMultiBody(0, wall_col, wall_visual, basePosition=[-2, 0, 1])
        # x+ wall
        p.createMultiBody(0, wall_col, wall_visual, basePosition=[2, 0, 1])

        wall_visual_y = p.createVisualShape(p.GEOM_BOX, halfExtents=[2, 0.1, 1])
        wall_col_y = p.createCollisionShape(p.GEOM_BOX, halfExtents=[2, 0.1, 1])
        # y- wall
        p.createMultiBody(0, wall_col_y, wall_visual_y, basePosition=[0, -2, 1])
        # y+ wall
        p.createMultiBody(0, wall_col_y, wall_visual_y, basePosition=[0, 2, 1])

        # Add spheres
        self.objects = []
        for i in range(num_spheres):
            radius = np.random.uniform(0.1, 0.3)
            mass = np.random.uniform(0.5, 2.0)
            col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
            vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=[np.random.random(), np.random.random(), np.random.random(), 1])

            x = np.random.uniform(-1.5, 1.5)
            y = np.random.uniform(-1.5, 1.5)
            z = np.random.uniform(0.5, 1.5)

            body_id = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id, basePosition=[x, y, z])

            # Initial velocity
            vx = np.random.uniform(-2, 2)
            vy = np.random.uniform(-2, 2)
            vz = np.random.uniform(-1, 1)
            p.resetBaseVelocity(body_id, linearVelocity=[vx, vy, vz])

            # Change dynamics (restitution = bounciness)
            p.changeDynamics(body_id, -1, restitution=0.9)

            # Store color for appearance embedding
            # visual shape info isn't easily retrievable in a simple way without storing it,
            # though p.getVisualShapeData exists.
            # We'll just generate a consistent color here or query it.
            # Let's simple store a random color or the one we set.
            # The one we set above: rgbaColor=[..., ..., ..., 1]
            # For simplicity, let's just add a random color property to the object dict
            color = [np.random.random(), np.random.random(), np.random.random()]

            self.objects.append({
                'id': body_id,
                'radius': radius,
                'mass': mass,
                'color': color
            })

    def step(self):
        p.stepSimulation()

    def get_state(self):
        """
        Returns a list of object states.
        Each state: [x, y, z, vx, vy, vz, radius, mass, qx, qy, qz, qw]
        """
        states = []
        for obj in self.objects:
            pos, orn = p.getBasePositionAndOrientation(obj['id'])
            lin_vel, ang_vel = p.getBaseVelocity(obj['id'])

            # Feature vector:
            # Pos (3) + Vel (3) + Radius (1) + Mass (1) + Orientation (4) + Color (3) = 15 dims
            # This "Color" serves as the appearance embedding for future rendering.
            state = list(pos) + list(lin_vel) + [obj['radius'], obj['mass']] + list(orn) + obj['color']
            states.append(state)
        return np.array(states)

    def disconnect(self):
        p.disconnect()
