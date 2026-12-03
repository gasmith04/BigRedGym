from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg


class Go2PayloadCfg(Go2TrotCfg):
    class control(Go2TrotCfg.control):
        # Policy stays at 50 Hz; PD and contacts run 4 substeps per action so
        # the policy can't exploit coarse 20 ms physics the robot doesn't have.
        desired_sim_frequency = 200
        # Reward-only fore-aft thigh sweep [rad] that scales with commanded
        # speed. 0.6 rad moves the foot about +/-0.17 m, which covers 1.4 m/s
        # at 2 Hz (1.2 to 1.6 m/s across gait_freq).
        stride_amplitude_max = 0.6
        # Narrow band around deploy's fixed 2 Hz gait clock.
        gait_freq = [1.75, 2.25]
        # Action EMA time constant [s]; set the deploy runner's ema_time_const
        # to the same value. 0.02 s gives alpha = 0.63 at 50 Hz, halving
        # alternating 25 Hz jitter while lagging the 2 Hz gait by ~14 deg.
        action_ema_time_const = 0.02
        # Per-episode actuation latency [s], in 5 ms physics substeps: the PD
        # loop holds the previous target this long after each new action.
        # Covers inference plus DDS on hardware; at most one policy step.
        action_delay_range = [0.01, 0.02]

    class commands(Go2TrotCfg.commands):
        class ranges(Go2TrotCfg.commands.ranges):
            # Tops out where the capped reference stride can still keep up.
            lin_vel_x = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
            # Fixed height: the actor doesn't observe it, matching deploy.
            base_height = [0.30, 0.30]

        # Idle commands park the gait clock and the robot stands still. Commands
        # with norm([vx, vy, yaw]) below stand_threshold are zeroed, as the
        # deploy deadband does, and stand_probability adds more stand examples
        # on top of the zero commands Go2Trot already draws.
        stand_when_idle = True
        stand_threshold = 0.1
        stand_probability = 0.05

    class domain_randomization(Go2TrotCfg.domain_randomization):
        class startup(Go2TrotCfg.domain_randomization.startup):
            # Rubber feet on lab floors likely grip above 1.0, where a foot
            # that slides in sim instead catches and drags.
            contact_friction_range = [0.4, 1.25]

        class episode(Go2TrotCfg.domain_randomization.episode):
            # Real motors track the swing flex worse than sim, so bias Kp low.
            scale_ranges = {
                **Go2TrotCfg.domain_randomization.episode.scale_ranges,
                "p_gains": [0.8, 1.1],
            }

        class payload(Go2TrotCfg.domain_randomization.payload):
            mass_range = [0.0, 9.0]
            # Base collision box top is z=0.057; box center sits half its
            # height above that. Re-measure against the hardware mount.
            mount_pos = [0.0, 0.0, 0.097]
            com_offset_range = [[-0.05, 0.05], [-0.02, 0.02], [-0.01, 0.02]]
            size = [0.2, 0.12, 0.08]

    class asset(Go2TrotCfg.asset):
        # Bodies the collision reward counts on the ground; feet are separate.
        penalize_contacts_on = ["thigh", "calf"]

    class reward_settings(Go2TrotCfg.reward_settings):
        # Swing-foot apex clearance [m] for swing_height; the reference gait's
        # swing flexion lifts the foot about this much at 0.30 m.
        swing_height = 0.08

    class scaling(Go2TrotCfg.scaling):
        dof_pos_target = 4 * [0.2, 0.5, 0.5]
        base_height_target = 0.3
        # [mass kg, COM offset x, y, z m], matching domain_randomization.payload.
        payload_obs = [9.0, 0.05, 0.02, 0.02]


class Go2PayloadRunnerCfg(Go2TrotRunnerCfg):
    class actor(Go2TrotRunnerCfg.actor):
        # Matches the deploy obs_vector: no height target, no payload sensor.
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "phase_obs",
            "phase_frequency",
        ]

        class noise(Go2TrotRunnerCfg.actor.noise):
            # Std in physical units, keyed by actor obs name; the runner always
            # applies it (add_noise is unused) and divides by obs scaling.
            # Std of Unitree rl_gym's uniform Go2 noise (its scale / sqrt(3)),
            # except gyro and joint velocity: the 11/30 hardware log had
            # 0.22-0.36 rad/s gyro roll/pitch and 0.9-2.0 rad/s joint velocity
            # above 10 Hz while standing, 2-4x what those levels put there.
            # Full coverage (0.3, 1.5) trained poorly alongside other changes,
            # so these sit a quarter of the way from rl_gym's 0.115 and 0.87.
            base_ang_vel = 0.161  # rad/s
            projected_gravity = 0.029
            dof_pos_obs = 0.006  # rad
            dof_vel = 1.03  # rad/s

    class critic(Go2TrotRunnerCfg.critic):
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "phase_obs",
            "phase_frequency",
            "payload_obs",
        ]

        class reward(Go2TrotRunnerCfg.critic.reward):
            class weights(Go2TrotRunnerCfg.critic.reward.weights):
                tracking_lin_vel = 6.0
                orientation = 2.0
                min_base_height = 0.0
                tracking_base_height = 4.0
                hip_splay = 0.5
                # action_rate sees the smoothed target; this sees the raw
                # output, so the EMA can't hide jitter from the reward.
                raw_action_rate = 0.6
                # Hardware dragged its feet: the Nov24 policy spent ~40% of
                # scheduled swing below 2 cm and ~20% of it in contact.
                swing_height = 3.0
                feet_slip = 1.0
                # Joint velocity once parked, so standing doesn't fidget.
                stand_still = 0.2
                # The Dec03 9 kg policy walked with hind thighs/calves touching
                # the ground 6-25% of the time; nothing else penalized it.
                collision = 1.0

    class runner(Go2TrotRunnerCfg.runner):
        experiment_name = "go2payload"
        max_iterations = 2000
