from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class ConstellationConfig:
    satellites: int
    planes: int
    altitude_km: float = 1050.0
    inclination_deg: float = 53.0
    eccentricity: float = 0.0
    walker_phasing: int = 1

    @property
    def sats_per_plane(self) -> int:
        if self.satellites % self.planes != 0:
            raise ValueError(
                f"satellites={self.satellites} must be divisible by planes={self.planes}"
            )
        return self.satellites // self.planes

    @property
    def orbital_radius_km(self) -> float:
        return EARTH_RADIUS_KM + self.altitude_km


@dataclass(frozen=True)
class Snapshot:
    positions_km: np.ndarray
    plane_ids: np.ndarray
    slot_ids: np.ndarray
    time_s: float
    config: ConstellationConfig


class WalkerConstellation:
    """Simple circular Walker-delta constellation generator.

    This is a reproducible LEO topology generator, not a full SGP4/TLE physical
    simulator. It keeps the article-scale orbital parameters while avoiding a
    dependency on external TLE catalogues.
    """

    def __init__(self, config: ConstellationConfig):
        if config.eccentricity != 0:
            raise ValueError("This generator implements circular orbits only (eccentricity=0).")
        self.config = config
        self._inclination_rad = np.deg2rad(config.inclination_deg)
        self._mean_motion_rad_s = np.sqrt(MU_EARTH_KM3_S2 / config.orbital_radius_km**3)

    def snapshot(self, time_s: float) -> Snapshot:
        cfg = self.config
        positions: list[np.ndarray] = []
        plane_ids: list[int] = []
        slot_ids: list[int] = []
        radius = cfg.orbital_radius_km

        for plane in range(cfg.planes):
            raan = 2.0 * np.pi * plane / cfg.planes
            plane_phase = 2.0 * np.pi * cfg.walker_phasing * plane / cfg.satellites
            for slot in range(cfg.sats_per_plane):
                anomaly = (
                    2.0 * np.pi * slot / cfg.sats_per_plane
                    + plane_phase
                    + self._mean_motion_rad_s * time_s
                )
                positions.append(self._eci_position(radius, raan, anomaly))
                plane_ids.append(plane)
                slot_ids.append(slot)

        return Snapshot(
            positions_km=np.vstack(positions).astype(np.float64),
            plane_ids=np.asarray(plane_ids, dtype=np.int64),
            slot_ids=np.asarray(slot_ids, dtype=np.int64),
            time_s=float(time_s),
            config=cfg,
        )

    def _eci_position(self, radius_km: float, raan: float, argument_of_latitude: float) -> np.ndarray:
        cos_o = np.cos(raan)
        sin_o = np.sin(raan)
        cos_u = np.cos(argument_of_latitude)
        sin_u = np.sin(argument_of_latitude)
        cos_i = np.cos(self._inclination_rad)
        sin_i = np.sin(self._inclination_rad)

        return np.asarray(
            [
                radius_km * (cos_o * cos_u - sin_o * sin_u * cos_i),
                radius_km * (sin_o * cos_u + cos_o * sin_u * cos_i),
                radius_km * (sin_u * sin_i),
            ],
            dtype=np.float64,
        )


def make_snapshot(
    satellites: int,
    planes: int,
    time_s: float,
    constellation_cfg: dict,
) -> Snapshot:
    cfg = ConstellationConfig(
        satellites=satellites,
        planes=planes,
        altitude_km=float(constellation_cfg["altitude_km"]),
        inclination_deg=float(constellation_cfg["inclination_deg"]),
        eccentricity=float(constellation_cfg.get("eccentricity", 0.0)),
        walker_phasing=int(constellation_cfg.get("walker_phasing", 1)),
    )
    return WalkerConstellation(cfg).snapshot(time_s)
