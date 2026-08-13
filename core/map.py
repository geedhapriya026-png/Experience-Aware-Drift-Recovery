"""
Indoor Map Engine – generates and manages a realistic 2-D indoor environment.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.collision import CollisionSystem
from core.landmark_generator import Landmark, LandmarkGenerator
from utils.geometry import Point, Rect, distance, point_in_rect, rect_center


# ---------------------------------------------------------------------------
# Entity classes
# ---------------------------------------------------------------------------

@dataclass
class Wall:
    wall_id: str
    x: float
    y: float
    width: float
    height: float
    color: Tuple[int, int, int] = (56, 132, 255)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    def to_dict(self) -> Dict:
        return {
            "wall_id": self.wall_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "color": list(self.color),
        }


@dataclass
class Room:
    room_id: str
    name: str
    room_type: str
    x: float
    y: float
    width: float
    height: float
    color: Tuple[int, int, int] = (40, 45, 55)
    label_color: Tuple[int, int, int] = (200, 210, 220)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    @property
    def center(self) -> Point:
        return rect_center(self.rect)

    def contains(self, point: Point) -> bool:
        return point_in_rect(point, self.rect)

    def to_dict(self) -> Dict:
        return {
            "room_id": self.room_id,
            "name": self.name,
            "room_type": self.room_type,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class Door:
    door_id: str
    x: float
    y: float
    width: float
    height: float
    orientation: str  # "horizontal" | "vertical"
    color: Tuple[int, int, int] = (180, 140, 60)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    def to_dict(self) -> Dict:
        return {
            "door_id": self.door_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "orientation": self.orientation,
        }


@dataclass
class Corridor:
    corridor_id: str
    x: float
    y: float
    width: float
    height: float
    color: Tuple[int, int, int] = (32, 36, 44)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    def to_dict(self) -> Dict:
        return {
            "corridor_id": self.corridor_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class Intersection:
    intersection_id: str
    x: float
    y: float
    width: float
    height: float
    kind: str  # "T" | "cross" | "L" | "open"
    color: Tuple[int, int, int] = (36, 42, 52)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    @property
    def center(self) -> Point:
        return rect_center(self.rect)

    def to_dict(self) -> Dict:
        return {
            "intersection_id": self.intersection_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "kind": self.kind,
        }


@dataclass
class Obstacle:
    obstacle_id: str
    name: str
    x: float
    y: float
    width: float
    height: float
    color: Tuple[int, int, int] = (243, 156, 18)

    @property
    def rect(self) -> Rect:
        return self.x, self.y, self.width, self.height

    def to_dict(self) -> Dict:
        return {
            "obstacle_id": self.obstacle_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


# ---------------------------------------------------------------------------
# Map Engine
# ---------------------------------------------------------------------------

class Map:
    """
    Complete indoor map representation and query API.
    World size is fixed at 3000 × 2000 pixels.
    """

    WORLD_WIDTH = 3000.0
    WORLD_HEIGHT = 2000.0
    WALL_THICKNESS = 14.0

    def __init__(self, seed: Optional[int] = 42) -> None:
        self.seed = seed
        self.walls: List[Wall] = []
        self.rooms: List[Room] = []
        self.doors: List[Door] = []
        self.corridors: List[Corridor] = []
        self.intersections: List[Intersection] = []
        self.obstacles: List[Obstacle] = []
        self.landmarks: List[Landmark] = []

        self._wall_rects: List[Rect] = []
        self._obstacle_rects: List[Rect] = []
        self._free_zones: List[Rect] = []  # corridors + rooms interiors
        self._generated = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> None:
        """Build the complete indoor layout."""
        self.reset()
        self._build_layout()
        self._place_obstacles()
        self._generate_landmarks()
        self._cache_collision_data()
        self._generated = True

    def load(self) -> None:
        """Alias for generate – future versions may load from file."""
        self.generate()

    def reset(self) -> None:
        self.walls.clear()
        self.rooms.clear()
        self.doors.clear()
        self.corridors.clear()
        self.intersections.clear()
        self.obstacles.clear()
        self.landmarks.clear()
        self._wall_rects.clear()
        self._obstacle_rects.clear()
        self._free_zones.clear()
        self._generated = False

    def update(self, dt: float) -> None:
        """Reserved for dynamic map elements (none in foundation)."""
        pass

    def draw(self, surface, camera, renderer) -> None:
        """Delegate rendering to the MapRenderer."""
        renderer.draw(surface, self, camera)

    def is_collision(
        self,
        position: Point,
        radius: float = 18.0,
    ) -> bool:
        """Return True if a circular body at position collides with solid geometry."""
        if not self._generated:
            return False
        return not CollisionSystem.is_position_free(
            position, radius, self._wall_rects, self._obstacle_rects
        )

    def get_room(self, position: Point) -> Optional[Room]:
        """Return the room containing the given world position, or None."""
        for room in self.rooms:
            if room.contains(position):
                return room
        return None

    def get_random_free_position(
        self,
        robot_radius: float = 18.0,
        max_attempts: int = 80,
    ) -> Optional[Point]:
        """Sample a free position inside corridors or rooms."""
        rng = np.random.default_rng(None)
        for _ in range(max_attempts):
            if not self._free_zones:
                break
            zone = self._free_zones[int(rng.integers(0, len(self._free_zones)))]
            x = float(rng.uniform(zone[0] + robot_radius, zone[0] + zone[2] - robot_radius))
            y = float(rng.uniform(zone[1] + robot_radius, zone[1] + zone[3] - robot_radius))
            pos = (x, y)
            if not self.is_collision(pos, robot_radius):
                return pos
        return None

    def get_visible_landmarks(
        self,
        position: Point,
        max_range: Optional[float] = None,
    ) -> List[Landmark]:
        """Return landmarks whose visibility radius covers the query position."""
        result = []
        for lm in self.landmarks:
            d = distance(position, lm.position)
            limit = max_range if max_range is not None else lm.visibility_radius
            if d <= limit:
                result.append(lm)
        return result

    def get_nearest_landmark(
        self,
        position: Point,
    ) -> Optional[Landmark]:
        """Return the closest landmark to the given position."""
        if not self.landmarks:
            return None
        return min(self.landmarks, key=lambda lm: distance(position, lm.position))

    def distance_between_points(self, a: Point, b: Point) -> float:
        return distance(a, b)

    def get_wall_rects(self) -> List[Rect]:
        return list(self._wall_rects)

    def get_obstacle_rects(self) -> List[Rect]:
        return list(self._obstacle_rects)

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        """Construct a realistic research-lab / university floor plan."""
        t = self.WALL_THICKNESS

        # Outer boundary walls
        self._add_wall(0, 0, self.WORLD_WIDTH, t)
        self._add_wall(0, self.WORLD_HEIGHT - t, self.WORLD_WIDTH, t)
        self._add_wall(0, 0, t, self.WORLD_HEIGHT)
        self._add_wall(self.WORLD_WIDTH - t, 0, t, self.WORLD_HEIGHT)

        # ---- Main horizontal corridor (spine) ----
        main_corr_y = 900
        main_corr_h = 160
        self._add_corridor(t, main_corr_y, self.WORLD_WIDTH - 2 * t, main_corr_h)
        self._add_wall(t, main_corr_y - t, self.WORLD_WIDTH - 2 * t, t)
        self._add_wall(t, main_corr_y + main_corr_h, self.WORLD_WIDTH - 2 * t, t)

        # ---- Vertical corridors ----
        # Left vertical
        self._add_corridor(280, t, 140, main_corr_y - t)
        self._add_wall(280 - t, t, t, main_corr_y - t)
        self._add_wall(280 + 140, t, t, main_corr_y - t)

        # Center vertical
        self._add_corridor(1400, t, 140, main_corr_y - t)
        self._add_wall(1400 - t, t, t, main_corr_y - t)
        self._add_wall(1400 + 140, t, t, main_corr_y - t)

        # Right vertical
        self._add_corridor(2500, t, 140, main_corr_y - t)
        self._add_wall(2500 - t, t, t, main_corr_y - t)
        self._add_wall(2500 + 140, t, t, main_corr_y - t)

        # Lower verticals
        self._add_corridor(280, main_corr_y + main_corr_h, 140, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(280 - t, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(280 + 140, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)

        self._add_corridor(1400, main_corr_y + main_corr_h, 140, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(1400 - t, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(1400 + 140, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)

        self._add_corridor(2500, main_corr_y + main_corr_h, 140, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(2500 - t, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)
        self._add_wall(2500 + 140, main_corr_y + main_corr_h, t, self.WORLD_HEIGHT - main_corr_y - main_corr_h - t)

        # ---- Intersections ----
        self._add_intersection(280, main_corr_y, 140, main_corr_h, "cross")
        self._add_intersection(1400, main_corr_y, 140, main_corr_h, "cross")
        self._add_intersection(2500, main_corr_y, 140, main_corr_h, "cross")

        # ---- Rooms (upper wing) ----
        # Row of offices / labs above main corridor
        self._add_room("Office A", "Office", 40, 40, 220, 300)
        self._add_door(280 - 20, 200, 20, 50, "vertical")

        self._add_room("Lab 1", "Laboratory", 440, 40, 400, 380)
        self._add_door(600, 420 - 20, 60, 20, "horizontal")

        self._add_room("Meeting Room", "Meeting Room", 860, 40, 320, 280)
        self._add_door(980, 320 - 20, 60, 20, "horizontal")

        self._add_room("Server Room", "Server Room", 860, 360, 320, 220)
        self._add_door(980, 360 - 20, 60, 20, "horizontal")

        self._add_room("Lab 2", "Laboratory", 1560, 40, 450, 400)
        self._add_door(1700, 440 - 20, 70, 20, "horizontal")

        self._add_room("Control Room", "Control Room", 2030, 40, 300, 340)
        self._add_door(2150, 380 - 20, 60, 20, "horizontal")

        self._add_room("Storage North", "Storage Room", 2660, 40, 280, 280)
        self._add_door(2660 - 20, 160, 20, 50, "vertical")

        # Reception / Lobby (large open area left of main corridor)
        self._add_room("Reception", "Reception", 40, 460, 220, 400)
        self._add_door(260, 620, 20, 70, "vertical")

        # ---- Rooms (lower wing) ----
        self._add_room("Office B", "Office", 40, 1120, 220, 320)
        self._add_door(260, 1240, 20, 50, "vertical")

        self._add_room("Lab 3", "Laboratory", 440, 1120, 420, 400)
        self._add_door(620, 1120 - 20, 70, 20, "horizontal")

        self._add_room("Conference", "Meeting Room", 880, 1120, 360, 300)
        self._add_door(1020, 1120 - 20, 60, 20, "horizontal")

        self._add_room("Storage South", "Storage Room", 880, 1460, 360, 280)
        self._add_door(1020, 1460 - 20, 60, 20, "horizontal")

        self._add_room("Lab 4", "Laboratory", 1560, 1120, 450, 420)
        self._add_door(1720, 1120 - 20, 70, 20, "horizontal")

        self._add_room("Office C", "Office", 2030, 1120, 300, 280)
        self._add_door(2150, 1120 - 20, 60, 20, "horizontal")

        self._add_room("Hallway East", "Hallway", 2660, 1120, 280, 500)
        self._add_door(2660 - 20, 1300, 20, 60, "vertical")

        # Open lobby area near center lower
        self._add_room("Open Lobby", "Reception", 440, 1580, 420, 280)

    def _add_wall(self, x: float, y: float, w: float, h: float) -> None:
        self.walls.append(
            Wall(
                wall_id=str(uuid.uuid4())[:8],
                x=x,
                y=y,
                width=w,
                height=h,
            )
        )

    def _add_room(
        self,
        name: str,
        room_type: str,
        x: float,
        y: float,
        w: float,
        h: float,
    ) -> None:
        self.rooms.append(
            Room(
                room_id=str(uuid.uuid4())[:8],
                name=name,
                room_type=room_type,
                x=x,
                y=y,
                width=w,
                height=h,
            )
        )
        # Interior free zone (inset)
        inset = 8.0
        self._free_zones.append((x + inset, y + inset, w - 2 * inset, h - 2 * inset))

    def _add_door(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        orientation: str,
    ) -> None:
        self.doors.append(
            Door(
                door_id=str(uuid.uuid4())[:8],
                x=x,
                y=y,
                width=w,
                height=h,
                orientation=orientation,
            )
        )

    def _add_corridor(self, x: float, y: float, w: float, h: float) -> None:
        self.corridors.append(
            Corridor(
                corridor_id=str(uuid.uuid4())[:8],
                x=x,
                y=y,
                width=w,
                height=h,
            )
        )
        self._free_zones.append((x, y, w, h))

    def _add_intersection(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str,
    ) -> None:
        self.intersections.append(
            Intersection(
                intersection_id=str(uuid.uuid4())[:8],
                x=x,
                y=y,
                width=w,
                height=h,
                kind=kind,
            )
        )

    def _place_obstacles(self) -> None:
        """Place a modest number of realistic obstacles that do not block paths."""
        placements = [
            ("Cabinet", 80, 100, 50, 80),
            ("Table", 500, 120, 90, 50),
            ("Printer", 700, 80, 40, 35),
            ("Storage Rack", 1000, 80, 60, 100),
            ("Machine", 1700, 100, 80, 60),
            ("Box Stack", 2100, 80, 45, 45),
            ("Cabinet", 2700, 100, 50, 70),
            ("Table", 100, 1200, 80, 45),
            ("Storage Rack", 500, 1300, 55, 90),
            ("Printer", 1100, 1200, 40, 35),
            ("Machine", 1750, 1250, 70, 55),
            ("Box Stack", 2200, 1200, 40, 40),
            ("Cabinet", 2750, 1300, 50, 80),
            ("Reception Desk", 80, 600, 100, 40),
            ("Water Dispenser", 300, 950, 30, 30),
        ]
        for name, x, y, w, h in placements:
            self.obstacles.append(
                Obstacle(
                    obstacle_id=str(uuid.uuid4())[:8],
                    name=name,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                )
            )

    def _generate_landmarks(self) -> None:
        """Create 15–20 landmarks near doors, intersections and open areas."""
        candidates: List[Point] = []

        # Near doors
        for door in self.doors:
            cx, cy = rect_center(door.rect)
            candidates.append((cx, cy))
            candidates.append((cx + 30, cy + 20))
            candidates.append((cx - 25, cy - 15))

        # Intersection centers
        for inter in self.intersections:
            candidates.append(inter.center)

        # Room entrances / centers (offset)
        for room in self.rooms:
            cx, cy = room.center
            candidates.append((cx, cy - room.height * 0.3))
            candidates.append((room.x + 40, room.y + 40))

        # Corridor mid points
        for corr in self.corridors:
            candidates.append(rect_center(corr.rect))

        generator = LandmarkGenerator(seed=self.seed)
        self.landmarks = generator.generate(candidates, count=18, min_separation=130.0)

    def _cache_collision_data(self) -> None:
        self._wall_rects = [w.rect for w in self.walls]
        self._obstacle_rects = [o.rect for o in self.obstacles]

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict:
        return {
            "world_width": self.WORLD_WIDTH,
            "world_height": self.WORLD_HEIGHT,
            "walls": [w.to_dict() for w in self.walls],
            "rooms": [r.to_dict() for r in self.rooms],
            "doors": [d.to_dict() for d in self.doors],
            "corridors": [c.to_dict() for c in self.corridors],
            "intersections": [i.to_dict() for i in self.intersections],
            "obstacles": [o.to_dict() for o in self.obstacles],
            "landmarks": [lm.to_dict() for lm in self.landmarks],
        }
