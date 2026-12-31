"""Predict object contacts at the palm and four links of each finger."""

import torch
from motrix_rl_supermimic.world_state import BernoulliState, StateTerm, WorldState

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CONTACT_GEOMS

from .dynamics import DOF

GRASP_WIDTH = DOF + 1


def grasp_features(state: WorldState) -> torch.Tensor:
    """Seed from measured contacts, then feed back the framework's differentiable probabilities."""
    return state["grasp"]


def grasp_term(query):
    """Combine each link's primary collider with its optional cover or pad."""
    groups = [[name for name in HAND_CONTACT_GEOMS if name.startswith("right_palm")]]
    for finger in range(1, 6):
        for link in range(1, 5):
            prefix = f"right_finger{finger}_link{link}_"
            group = [name for name in HAND_CONTACT_GEOMS if name.startswith(prefix)]
            if link == 4:
                group.append(f"right_finger{finger}_tip_sensor_col")
            groups.append(group)
    if (
        len(groups) != GRASP_WIDTH
        or not all(1 <= len(group) <= 2 for group in groups)
        or sorted(name for group in groups for name in group) != sorted(HAND_CONTACT_GEOMS)
    ):
        raise ValueError("Unexpected Hand2 contact layout")
    # Repeating the first collider handles links with no secondary cover.
    indices = torch.tensor([[HAND_CONTACT_GEOMS.index(g[0]), HAND_CONTACT_GEOMS.index(g[-1])] for g in groups])

    def capture(mask: torch.Tensor) -> torch.Tensor:
        hand = (mask.reshape(len(mask), len(HAND_CONTACT_GEOMS), -1) > 0).any(-1)
        return hand[:, indices].any(-1).float()

    return StateTerm(
        capture,
        query,
        representation=BernoulliState(GRASP_WIDTH, loss_weight=0.5 / GRASP_WIDTH, initial_logit=-4.0),
    )
