import math

import torch

from gym.envs.base.domain_randomization import payload_mass_range
from gym.envs.go2.go2trot import Go2Trot
from gym.utils.sampling import masked_update, torch_rand_float


class Go2Payload(Go2Trot):
    """Go2Trot carrying a rigidly attached payload resampled every episode.

    Domain randomization folds the payload into the base link's mass
    properties, so ``link_mass`` already includes it.
    """

    def _init_buffers(self):
        self.base_height_target = torch.zeros(
            self.num_envs, 1, dtype=torch.float, device=self.device
        )
        super()._init_buffers()
        # Privileged critic observation: [mass, COM offset from mount_pos].
        # Stays zero when the payload is disabled.
        self.payload_obs = torch.zeros(
            self.num_envs, 4, dtype=torch.float, device=self.device
        )
        self._payload_enabled = payload_mass_range(self.cfg) is not None
        # Configs saved before the payload existed have no payload block.
        payload_cfg = getattr(self.cfg.domain_randomization, "payload", None)
        self._payload_mount_pos = torch.tensor(
            payload_cfg.mount_pos if payload_cfg else [0.0, 0.0, 0.0],
            dtype=torch.float,
            device=self.device,
        )
        self._init_action_smoothing()
        # Policy output before the EMA, so the reward sees jitter it filters.
        self.raw_action = torch.zeros_like(self.dof_pos_target)
        self.last_raw_action = torch.zeros_like(self.dof_pos_target)
        self._init_action_delay()
        self._init_stand_mode()

    def _init_stand_mode(self):
        """Stand still on idle commands: the gait clock parks, as on deploy.

        An idle env reports phase_frequency 0 and runs its clock on to the next
        multiple of pi, where every leg's sin(phase) is 0: no scheduled swing,
        and the reference gait is the standing pose.
        """
        # Configs saved before stand mode existed trot in place at zero command.
        self._stand_when_idle = getattr(self.cfg.commands, "stand_when_idle", False)
        self.standing = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device
        )
        self.parked = torch.zeros_like(self.standing)
        # Gait clock rate that runs while walking and during the wind-down.
        self._gait_frequency = self.phase_frequency.clone()

    def _init_action_delay(self):
        """Per-env actuation latency in physics substeps, resampled at reset."""
        # Configs saved before the delay existed apply targets immediately.
        low, high = getattr(self.cfg.control, "action_delay_range", [0.0, 0.0])
        decimation = self.cfg.control.decimation
        substep_dt = self.dt / decimation
        self._action_delay_bounds = (round(low / substep_dt), round(high / substep_dt))
        if not 0 <= self._action_delay_bounds[0] <= self._action_delay_bounds[1]:
            raise ValueError(f"action_delay_range must be increasing, got {low, high}")
        if self._action_delay_bounds[1] > decimation:
            raise ValueError(
                f"action_delay_range {high} s exceeds one policy step ({self.dt} s)"
            )
        self.action_delay = torch.zeros(
            self.num_envs, 1, dtype=torch.long, device=self.device
        )
        self._previous_dof_pos_target = torch.zeros_like(self.dof_pos_target)
        self._substep = 0

    def _pd_position_target(self):
        """Hold the previous target until this env's delay has elapsed."""
        late = self._substep < self.action_delay
        self._substep += 1
        return torch.where(late, self._previous_dof_pos_target, self.dof_pos_target)

    def _init_action_smoothing(self):
        """Same EMA as the deploy runner: alpha = 1 - exp(-ctrl_dt / tau)."""
        # Configs saved before smoothing existed apply raw actions.
        tau = getattr(self.cfg.control, "action_ema_time_const", 0.0)
        self._action_ema_alpha = -math.expm1(-self.dt / tau) if tau > 0 else 1.0

    def _smooth_dof_pos_target(self, target):
        """Blend a new action with the last applied target, as deploy does."""
        previous = self.dof_pos_history[:, : self.num_actuators]
        alpha = self._action_ema_alpha
        return alpha * target + (1 - alpha) * previous

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self.last_raw_action[:] = self.raw_action
        self.raw_action[:] = self.dof_pos_target
        # The actor observes the smoothed target, matching deploy's last_action.
        self.dof_pos_target = self._smooth_dof_pos_target(self.dof_pos_target)
        self._previous_dof_pos_target[:] = self.dof_pos_history[:, : self.num_actuators]
        self._substep = 0

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)
        low, high = self._action_delay_bounds
        delay = torch.randint(
            low, high + 1, self.action_delay.shape, device=self.device
        )
        masked_update(self.action_delay, delay, reset_mask)
        masked_update(self._gait_frequency, self.phase_frequency, reset_mask)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        masked_update(self.raw_action, self.dof_pos_target, reset_mask)
        self._update_payload_observation()

    def _resample_commands(self, command_mask):
        super()._resample_commands(command_mask)
        height = torch_rand_float(
            *self.command_ranges["base_height"],
            shape=self.base_height_target.shape,
            device=self.device,
        )
        masked_update(self.base_height_target, height, command_mask)
        masked_update(self.commands, self.commands * self._speed_scale(), command_mask)
        if self._stand_when_idle:
            self._resample_standing(command_mask)

    def _resample_standing(self, command_mask):
        """Zero idle commands (as deploy's deadband does) and add stand examples."""
        cfg = self.cfg.commands
        idle = torch.rand(self.num_envs, 1, device=self.device) < cfg.stand_probability
        idle |= self.commands.norm(dim=1, keepdim=True) < cfg.stand_threshold
        idle &= command_mask.unsqueeze(1)
        self.commands.masked_fill_(idle, 0.0)
        self.standing[:] = torch.where(command_mask.unsqueeze(1), idle, self.standing)
        self.parked &= self.standing
        self.phase_frequency[:] = torch.where(
            self.standing, torch.zeros_like(self._gait_frequency), self._gait_frequency
        )

    def update_standing_from_commands(self):
        """Teleop: apply deploy's idle deadband to commands set outside resampling."""
        if not self._stand_when_idle:
            return
        all_envs = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        stand_probability = self.cfg.commands.stand_probability
        self.cfg.commands.stand_probability = 0.0  # deterministic: idle only
        try:
            self._resample_standing(all_envs)
        finally:
            self.cfg.commands.stand_probability = stand_probability

    def _advance_phase(self):
        if not self._stand_when_idle:
            return super()._advance_phase()
        step = (
            2 * torch.pi * self.dt * self._gait_frequency / self.cfg.control.decimation
        )
        advanced = self.phase + step
        # Next multiple of pi at or after the current phase; stays put once there.
        stop = torch.ceil(self.phase / torch.pi) * torch.pi
        self.parked[:] = self.standing & (advanced >= stop)
        self.phase[:] = torch.where(self.parked, stop, advanced).remainder(2 * torch.pi)

    def _speed_scale(self):
        """Limit speed for tall poses. The trained 0.30 m pose uses full speed."""
        h0 = 0.33
        h_max = self.command_ranges["base_height"][1]
        if h_max <= h0:
            return torch.ones_like(self.base_height_target)
        frac = ((self.base_height_target - h0) / (h_max - h0)).clamp(0.0, 1.0)
        return 1.0 - 0.6 * frac

    def _update_gait_reference(self):
        super()._update_gait_reference()
        self.gait_reference += self._height_posture_offset()
        self.gait_reference += self._stride_offset()
        default = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
        lower = self._actuated_dof_pos_limits[:, 0] + 0.05 - default
        upper = self._actuated_dof_pos_limits[:, 1] - 0.05 - default
        self.gait_reference.clamp_(min=lower, max=upper)

    def _leg_depth(self):
        """Hip-to-foot height of the nominal pose at the commanded base height."""
        d0, h0 = 0.3183, 0.33
        return (d0 + self.base_height_target - h0).clamp(0.12, 0.40)

    def _stride_offset(self):
        """Thigh sweep that moves stance feet backward at the commanded speed.

        The body travels v / (2f) during half a cycle of stance. A foot moves
        -depth per radian of thigh, so x = v / (4f) cos(leg phase) needs an
        amplitude of v / (4 f depth).
        """
        offset = torch.zeros_like(self.gait_reference)
        # Configs saved before the stride existed keep stepping in place.
        limit = getattr(self.cfg.control, "stride_amplitude_max", 0.0)
        if limit <= 0.0:
            return offset
        # Idle envs report frequency 0 with a zero command; the clamp keeps 0/0 out.
        amplitude = self.commands[:, :1] / (
            4 * self.phase_frequency.clamp(min=0.5) * self._leg_depth()
        )
        amplitude = amplitude.clamp(-limit, limit)
        offset[:, 1::3] = -amplitude * torch.cos(self._leg_phases())
        return offset

    def _height_posture_offset(self):
        """Two-link leg IK used by the reward's height-adjusted gait reference."""
        leg_length, x0 = 0.213, -0.0915
        depth = self._leg_depth()
        radius = torch.sqrt(x0**2 + depth.square())
        half_knee = torch.acos((radius / (2 * leg_length)).clamp(max=1.0))
        thigh = torch.atan2(torch.full_like(depth, -x0), depth) + half_knee
        calf = -2.0 * half_knee
        offset = torch.zeros_like(self.gait_reference)
        offset[:, 1::3] = thigh - self.default_dof_pos[:, 1:2]
        offset[:, 2::3] = calf - self.default_dof_pos[:, 2:3]
        return offset

    def _reward_tracking_lin_vel(self):
        """Absolute planar error, so missing 0.5 m/s costs the same at any speed."""
        error = (self.commands[:, :2] - self.base_lin_vel[:, :2]).norm(dim=1)
        return self._sqrdexp(error) - 0.2 * error

    def _reward_raw_action_rate(self):
        """Penalize one-step changes in the policy output before smoothing."""
        return -(self.raw_action - self.last_raw_action).square().mean(dim=1)

    def _swing_height_target(self):
        """Half-sine foot clearance over each scheduled swing, zero in stance."""
        # Configs saved before the swing-height reward existed use 8 cm, which
        # is what the reference gait's swing flexion gives at 0.30 m.
        apex = getattr(self.cfg.reward_settings, "swing_height", 0.08)
        return apex * torch.relu(-torch.sin(self._leg_phases()))

    def _reward_stand_still(self):
        """Penalize joint motion once an idle env's gait clock has parked."""
        return -(self.parked.flatten() * self.dof_vel.square().mean(dim=1))

    def _foot_clearance(self):
        """Bottom of the 22 mm foot sphere above the flat ground plane."""
        return self._rigid_body_pos[:, self.feet_indices, 2] - 0.022

    def _reward_swing_height(self):
        """Penalize swing feet below the profile, so lifting late or landing
        early costs too. Linear, so a few cm short still matters; higher is free.
        """
        apex = getattr(self.cfg.reward_settings, "swing_height", 0.08)
        target = self._swing_height_target()
        shortfall = torch.relu(target - self._foot_clearance()) / apex
        return -shortfall.mean(dim=1)

    def _reward_feet_slip(self):
        """Penalize horizontal foot speed while the foot touches the ground.

        A binary contact, unlike swing_contact's load smoothstep, so a lightly
        loaded foot dragging forward is not nearly free.
        """
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        speed = self._rigid_body_lin_vel[:, self.feet_indices, :2].square().sum(-1)
        return -(contact * speed).mean(dim=1)

    def _reward_orientation(self):
        error = self.projected_gravity[:, :2].square() / 0.1
        return torch.exp(-error).sum(dim=1)

    def _reward_hip_splay(self):
        hips = [0, 3, 6, 9]
        return (
            -(self.dof_pos[:, hips] - self.default_dof_pos[:, hips]).square().sum(dim=1)
        )

    def _reward_tracking_base_height(self):
        error = (self.base_height - self.base_height_target).flatten()
        error = error / self.scales["base_height"]
        return self._sqrdexp(error, sigma=0.03) - 0.5 * error.abs()

    def _update_payload_observation(self):
        """Payloads only change at reset, so refresh the observation there."""
        if not self._payload_enabled:
            return
        randomizer = self.domain_randomizer
        self.payload_obs[:, 0] = randomizer.payload_mass
        self.payload_obs[:, 1:] = randomizer.payload_com - self._payload_mount_pos
