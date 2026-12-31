"""Wrist-local positions in the dataset's palm, five fingers x four links order."""

import xml.etree.ElementTree as ET

import torch
from motrix_env_core.math.rotation import mm3, mv3, quat_to_mat

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR, JOINT_NAMES


class HandKinematics:
    def __init__(self, device):
        root = ET.parse(ASSET_DIR / "hand2/mjcf/hand_palm.xml")
        bodies = [node for node in root.iter("body") if node.find("joint") is not None]
        if tuple(b.find("joint").get("name") for b in bodies) != JOINT_NAMES:
            raise ValueError("Expected a palm with five chains in canonical joint order")

        def values(nodes, name, default):
            return torch.tensor(
                [list(map(float, x.get(name, default).split())) for x in nodes],
                device=device,
            ).reshape(5, 4, -1)

        self.offset = values(bodies, "pos", "0 0 0")
        self.tips = torch.tensor(
            [
                list(map(float, root.find(f".//site[@name='right_finger{finger}_tip']").get("pos").split()))
                for finger in range(1, 6)
            ],
            device=device,
        )
        base = quat_to_mat(torch.nn.functional.normalize(values(bodies, "quat", "1 0 0 0").roll(-1, -1), dim=-1))
        axis = values([b.find("joint") for b in bodies], "axis", "0 0 1")
        # In B @ Rodrigues(axis, angle), only cos and sin vary during a rollout.
        # Precompute the three coefficients for each row of the rest frame B.
        self.parallel = (base @ axis.unsqueeze(-1)) * axis.unsqueeze(-2)
        self.cosine = base - self.parallel
        self.sine = torch.linalg.cross(base, axis.unsqueeze(-2))

    def __call__(self, q, *, centers=False):
        """Return palm and 20 joint origins, or the 20 finger segment midpoints."""
        # Only the midpoints require the last joint angle and fingertip sites.
        count = 4 if centers else 3
        angles = q.unflatten(-1, (5, 4))[..., :count, None, None]
        relative = (
            self.parallel[:, :count] + angles.cos() * self.cosine[:, :count] + angles.sin() * self.sine[:, :count]
        )
        root = torch.zeros_like(q[..., :3]).unsqueeze(-2)
        position = root + self.offset[:, 0]
        links = [position]
        rotation = relative[..., 0, :, :]
        for i in range(1, 4):
            position = position + mv3(rotation, self.offset[:, i])
            links.append(position)
            if i < count:
                # Let Inductor fuse the tiny matrix products and their gradients.
                rotation = mm3(rotation, relative[..., i, :, :])
        if centers:
            tip = position + mv3(rotation, self.tips)
            origin = torch.stack(links, -2)
            end = torch.stack((*links[1:], tip), -2)
            return ((origin + end) * 0.5).flatten(-3, -2)
        return torch.cat((root, torch.stack(links, -2).flatten(-3, -2)), -2)
