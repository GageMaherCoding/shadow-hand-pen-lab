"""Change pen–hand contact friction while keeping the same reset pose."""

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np


INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
CONTACT_RANDOM_STREAM = 8021


@dataclass(frozen=True)
class ContactPreset:
    slip_scale: float = 1.0
    twist_scale: float = 1.0
    hand_geom_prefixes: tuple[str, ...] = ()

    def friction_scale(self, hand_geom: str) -> tuple[float, ...]:
        if self.hand_geom_prefixes and not hand_geom.startswith(self.hand_geom_prefixes):
            return (1.0,) * 5
        return self.slip_scale, self.slip_scale, self.twist_scale, 1.0, 1.0


PRESETS = {
    "dry": ContactPreset(),
    "water_film_light": ContactPreset(0.80, 0.80),
    "water_film_medium": ContactPreset(0.55, 0.55),
    "water_film_heavy": ContactPreset(0.30, 0.30),
    "powder_on_thumb_index": ContactPreset(0.50, 0.50, ("robot0:C_th", "robot0:C_ff")),
    "grit_on_palm": ContactPreset(1.35, 1.35, ("robot0:C_palm", "robot0:C_lfmetacarpal")),
}
GENERALIZATION_PRESETS = {
    "water_film_intermediate": ContactPreset(0.42, 0.42),
    "splash_on_thumb_palm": ContactPreset(0.38, 0.38, ("robot0:C_th", "robot0:C_palm")),
}
ALL_PRESETS = {**PRESETS, **GENERALIZATION_PRESETS}


def pen_hand_geom_pairs(model: mujoco.MjModel) -> tuple[tuple[int, int], ...]:
    """Identify the model's dynamic pen–hand collision candidates."""
    pen_body = model.body("object").id
    hand_bodies = {
        index for index in range(model.nbody) if model.body(index).name.startswith("robot0:")
    }
    excluded_bodies = set(model.exclude_signature.tolist())
    geom_bodies = model.geom_bodyid
    pairs = []
    for pen_geom in np.flatnonzero(geom_bodies == pen_body):
        for hand_geom, body in enumerate(geom_bodies):
            if body not in hand_bodies:
                continue
            low, high = sorted((pen_body, int(body)))
            if (low << 16) + high in excluded_bodies:
                continue
            if (
                model.geom_contype[pen_geom] & model.geom_conaffinity[hand_geom]
                or model.geom_contype[hand_geom] & model.geom_conaffinity[pen_geom]
            ):
                pairs.append((int(pen_geom), hand_geom))
    if not pairs:
        raise ValueError("No pen–hand collision geoms were found in the Shadow Hand model.")
    return tuple(pairs)


def compile_contact_model(hand, preset: ContactPreset) -> mujoco.MjModel:
    original = hand.model
    spec = mujoco.MjSpec.from_file(hand.fullpath)
    existing_pairs = {
        frozenset((first, second))
        for first, second in zip(original.pair_geom1, original.pair_geom2, strict=True)
    }
    for pen, finger in pen_hand_geom_pairs(original):
        name = original.geom(finger).name
        if (
            frozenset((pen, finger)) in existing_pairs
            or original.geom_priority[pen] != original.geom_priority[finger]
            or not np.array_equal(original.geom_solref[pen], original.geom_solref[finger])
            or not np.array_equal(original.geom_solimp[pen], original.geom_solimp[finger])
        ):
            raise ValueError(f"Unsupported contact defaults for the pen and {name}.")

        # Equal-priority dynamic geoms use the maximum coefficient in MuJoCo 3.10.
        # An explicit pair overrides it without altering hand–hand or pen–floor grip.
        sliding, twist, rolling = np.maximum(original.geom_friction[pen], original.geom_friction[finger])
        dry = np.array([sliding, sliding, twist, rolling, rolling])
        spec.add_pair(
            geomname1=original.geom(pen).name,
            geomname2=name,
            condim=max(original.geom_condim[pen], original.geom_condim[finger]),
            solref=original.geom_solref[pen],
            solreffriction=(0.0, 0.0),
            solimp=original.geom_solimp[pen],
            margin=original.geom_margin[pen] + original.geom_margin[finger],
            gap=original.geom_gap[pen] + original.geom_gap[finger],
            friction=dry * preset.friction_scale(name),
        )
    return spec.compile()


class PenContactDisturbance(gym.Wrapper):
    """Apply the selected grip condition after the normal seeded reset settles."""

    def __init__(self, env: gym.Env, conditions: str | tuple[str, ...], *, seed: int | None = None):
        super().__init__(env)
        self._conditions = (conditions,) if isinstance(conditions, str) else tuple(conditions)
        if not self._conditions or set(self._conditions) - ALL_PRESETS.keys():
            raise ValueError(f"Choose contact conditions from {', '.join(ALL_PRESETS)}.")
        if len(set(self._conditions)) != len(self._conditions):
            raise ValueError("Pass each contact condition only once.")
        self.condition = self._conditions[0]
        self._profile_rng = np.random.default_rng(seed)
        self._hand = env.unwrapped
        self._dry_model, self._dry_data = self._hand.model, self._hand.data
        self._disturbed_model = None
        if self._conditions == ("dry",):
            return
        if env.render_mode is not None:
            raise ValueError("Use a headless simulation for contact disturbances and render it separately.")
        self._disturbed_model = compile_contact_model(self._hand, PRESETS["dry"])
        state_size = mujoco.mj_stateSize(self._dry_model, INTEGRATION_STATE)
        if mujoco.mj_stateSize(self._disturbed_model, INTEGRATION_STATE) != state_size:
            raise ValueError("The contact model changed the Shadow Hand integration state size.")
        self._disturbed_data = mujoco.MjData(self._disturbed_model)
        self._state = np.empty(state_size)
        fingers = {frozenset((pen, finger)): self._dry_model.geom(finger).name
                   for pen, finger in pen_hand_geom_pairs(self._dry_model)}
        pair_slots, hand_geoms = [], []
        pairs = zip(self._disturbed_model.pair_geom1, self._disturbed_model.pair_geom2, strict=True)
        for pair_id, geom_ids in enumerate(pairs):
            if name := fingers.get(frozenset(geom_ids)):
                pair_slots.append(pair_id)
                hand_geoms.append(name)
        if len(pair_slots) != len(fingers):
            raise ValueError("The compiled contact model lost a pen–hand pair.")
        self._pair_slots = pair_slots
        dry_friction = self._disturbed_model.pair_friction[pair_slots]
        self._friction = {
            name: dry_friction * [ALL_PRESETS[name].friction_scale(geom) for geom in hand_geoms]
            for name in self._conditions if name != "dry"
        }

    def _restore_dry_physics(self) -> None:
        self._hand.model = self._dry_model
        self._hand.data = self._dry_data

    def reset(self, *, seed=None, options=None):
        self._restore_dry_physics()
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._profile_rng = np.random.default_rng(np.random.SeedSequence((seed, CONTACT_RANDOM_STREAM)))
        index = self._profile_rng.integers(len(self._conditions)) if len(self._conditions) > 1 else 0
        self.condition = self._conditions[index]
        if self.condition != "dry":
            mujoco.mj_getState(self._dry_model, self._dry_data, self._state, INTEGRATION_STATE)
            self._disturbed_model.pair_friction[self._pair_slots] = self._friction[self.condition]
            mujoco.mj_resetData(self._disturbed_model, self._disturbed_data)
            mujoco.mj_setState(self._disturbed_model, self._disturbed_data, self._state, INTEGRATION_STATE)
            mujoco.mj_forward(self._disturbed_model, self._disturbed_data)
            self._hand.model = self._disturbed_model
            self._hand.data = self._disturbed_data
        return observation, info

    def close(self):
        self._restore_dry_physics()
        self.env.close()
