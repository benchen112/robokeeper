"""Ball types the keeper can track: size, air drag and appearance model.

Pick one with ``live_keeper.py --ball``. Drag is quadratic, deceleration
``drag_per_m * speed**2`` with ``drag_per_m = air density * Cd * area / (2 * mass)``.

* soccer: size 5, 0.11 m radius, ~430 g. Drag ~0.015/m, small over an 11 m
  shot, so it stays 0: the constant-velocity predictor it was tuned with.
* dodgeball: 8.25 in (0.105 m radius), 8 oz (0.227 kg), red foam. Theory
  (Cd 0.47) gives 0.043/m; fits to 22 tracked flights recorded 2026-12-05 gave
  0.036-0.06/m depending on the calibration, ~3x a soccer ball's. At 12 m/s
  that is ~6 m/s^2 of braking, ~60 ms later over 11 m. Its appearance
  model was trained on those flights (tools/train_dodgeball_verifier.py).
"""

from dataclasses import dataclass
from pathlib import Path

MODELS = Path(__file__).parent / "models"


@dataclass(frozen=True)
class Ball:
    name: str
    radius_m: float
    mass_kg: float
    drag_per_m: float
    appearance_model: str  # file in robokeeper/models/

    @property
    def appearance_model_path(self):
        return MODELS / self.appearance_model


BALLS = {
    "soccer": Ball("soccer", radius_m=0.11, mass_kg=0.43, drag_per_m=0.0,
                   appearance_model="ball_hog_trees.xml.gz"),
    "dodgeball": Ball("dodgeball", radius_m=0.105, mass_kg=0.227, drag_per_m=0.04,
                      appearance_model="dodgeball_hog_trees.xml.gz"),
}
