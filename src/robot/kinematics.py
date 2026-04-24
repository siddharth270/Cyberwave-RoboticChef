"""
Workspace boundaries and kinematic safety for SO-101.

Provides workspace zone management, reachability checks,
and trajectory validation before execution.
"""

import yaml
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from pathlib import Path

from src.robot.controller import ARM_JOINTS


@dataclass
class WorkspaceZone:
    """A named zone in the robot's workspace with approach and target positions."""

    name: str
    above: Dict[str, float]  # approach position (safe height)
    target: Dict[str, float]  # grasp or place position

    @property
    def approach(self) -> Dict[str, float]:
        return self.above


class WorkspaceManager:
    """
    Manages named positions and zones in the robot's workspace.

    Loads positions from workspace.yaml and provides methods to
    retrieve, validate, and modify them.
    """

    def __init__(self, config_path: str = "config/workspace.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.positions = self.config.get("positions", {})
        self.recipe = self.config.get("recipe", [])
        self.bounds = self.config.get("bounds", {})
        self._zones: Dict[str, WorkspaceZone] = {}
        self._parse_zones()

    def _parse_zones(self):
        """Parse config positions into WorkspaceZone objects."""
        for name, pos_data in self.positions.items():
            if isinstance(pos_data, dict) and "above" in pos_data:
                # This is a zone with above/grasp or above/place
                target_key = "grasp" if "grasp" in pos_data else "place"
                self._zones[name] = WorkspaceZone(
                    name=name,
                    above=pos_data["above"],
                    target=pos_data[target_key],
                )

    def get_zone(self, name: str) -> Optional[WorkspaceZone]:
        """Get a named workspace zone."""
        return self._zones.get(name)

    def get_position(self, name: str) -> Optional[Dict[str, float]]:
        """Get a named position (flat, like 'home')."""
        pos = self.positions.get(name)
        if isinstance(pos, dict) and "above" not in pos:
            return pos
        return None

    def get_home(self) -> Dict[str, float]:
        """Get home position."""
        return self.positions.get("home", {j: 0.0 for j in ARM_JOINTS})

    def get_recipe(self) -> List[str]:
        """Get the sandwich recipe (ordered list of ingredient names)."""
        return list(self.recipe)

    def get_ingredient_zone(self, ingredient: str) -> Optional[WorkspaceZone]:
        """
        Map an ingredient name from the recipe to a workspace zone.

        Handles bread_bottom and bread_top both mapping to the bread zone.
        """
        if ingredient in ("bread_bottom", "bread_top"):
            return self.get_zone("bread")
        return self.get_zone(ingredient)

    # ──────────────────────────────────────────────
    # Validation
    # ──────────────────────────────────────────────

    def is_in_bounds(self, positions: Dict[str, float]) -> bool:
        """Check if joint positions are within workspace bounds."""
        pan = positions.get("shoulder_pan", 0.0)
        pan_min = self.bounds.get("pan_min", -90.0)
        pan_max = self.bounds.get("pan_max", 90.0)
        return pan_min <= pan <= pan_max

    def joint_distance(
        self, pos_a: Dict[str, float], pos_b: Dict[str, float]
    ) -> float:
        """Compute max joint-space distance between two positions (degrees)."""
        max_delta = 0.0
        for joint in ARM_JOINTS:
            a = pos_a.get(joint, 0.0)
            b = pos_b.get(joint, 0.0)
            max_delta = max(max_delta, abs(a - b))
        return max_delta

    def is_reachable(self, positions: Dict[str, float]) -> bool:
        """
        Basic reachability check.

        For now this just validates bounds. Future: add IK-based checks.
        """
        return self.is_in_bounds(positions)

    # ──────────────────────────────────────────────
    # Calibration support
    # ──────────────────────────────────────────────

    def update_zone(
        self,
        name: str,
        above: Dict[str, float],
        target: Dict[str, float],
    ):
        """Update or create a workspace zone (used during calibration)."""
        self._zones[name] = WorkspaceZone(name=name, above=above, target=target)

        # Also update the config dict for saving
        target_key = "grasp"
        if name == "assembly":
            target_key = "place"

        self.positions[name] = {"above": above, target_key: target}

    # In WorkspaceManager.save(), replace the yaml.dump line with:
    def _convert_to_native(self, obj):
        """Convert numpy types to native Python for YAML serialization."""
        if isinstance(obj, dict):
            return {k: self._convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_native(v) for v in obj]
        elif hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        return obj

    def save(self, path: str = "config/workspace.yaml"):
        self.config["positions"] = self._convert_to_native(self.positions)
        with open(path, "w") as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)

    # ──────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────

    def list_zones(self) -> List[str]:
        """List all configured zone names."""
        return list(self._zones.keys())

    def __repr__(self):
        return f"WorkspaceManager(zones={self.list_zones()}, recipe={self.recipe})"
