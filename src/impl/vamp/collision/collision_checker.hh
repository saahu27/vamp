#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include <vamp/collision/environment.hh>
#include <vamp/planning/validate.hh>
#include <vamp/vector.hh>

namespace vamp::collision
{
    /**
     * Standalone SIMD rake collision checker for non-OMPL callers.
     *
     * Exposes VAMP's rake FK/CC engine (`fkcc` / `fkcc_attach`) without requiring
     * an OMPL planner instance. Intended for MoveIt 2, TRAC_IK, Pinocchio
     * nullspace Cartesian planners, `vamprobots::collision`, and similar.
     */
    template <typename Robot, std::size_t rake = vamp::FloatVectorWidth>
    struct RakeCollisionChecker
    {
        using Configuration = typename Robot::Configuration;
        using EnvironmentV = Environment<FloatVector<rake>>;
        using ConfigurationBlock = typename Robot::template ConfigurationBlock<rake>;

        static constexpr std::size_t dimension = Robot::dimension;
        static constexpr std::size_t resolution = Robot::resolution;

        /**
         * Validate a single configuration by broadcasting it across the rake and
         * dispatching `fkcc_attach` when attachments are present, else `fkcc`.
         */
        [[nodiscard]] inline static auto
        validate_state(const Configuration &q, const EnvironmentV &env) noexcept -> bool
        {
            ConfigurationBlock block;
            for (auto i = 0U; i < dimension; ++i)
            {
                block[i] = q.broadcast(i);
            }
            return validate_block(block, env);
        }

        /**
         * Validate a straight-line motion between two configurations using VAMP's
         * rake swept-volume checker.
         */
        [[nodiscard]] inline static auto validate_motion(
            const Configuration &q_start,
            const Configuration &q_end,
            const EnvironmentV &env) noexcept -> bool
        {
            return planning::validate_motion<Robot, rake, resolution>(q_start, q_end, env);
        }

        /**
         * Validate a packed rake block. Dispatches `fkcc_attach` when
         * `env.attachments` is set, otherwise `fkcc`.
         */
        [[nodiscard]] inline static auto
        validate_block(const ConfigurationBlock &block, const EnvironmentV &env) noexcept -> bool
        {
            if (env.attachments)
            {
                return Robot::template fkcc_attach<rake>(env, block);
            }
            return Robot::template fkcc<rake>(env, block);
        }

        /**
         * Hierarchical rake filter over an SoA batch of configurations.
         *
         * `joint_rows[j]` points to a contiguous array of joint-`j` values for
         * `count` configurations (`count` must be <= 64). Configurations are
         * packed into rake-width blocks: if the block is entirely free, all
         * active lane bits are accepted; otherwise each lane is probed
         * individually. Partial trailing chunks (`count % rake != 0`) are padded
         * and only the live lanes contribute to the returned mask.
         *
         * @return Bit mask of collision-free configurations (bit `i` <=> config `i`).
         */
        [[nodiscard]] inline static auto validate_batch_soa_mask(
            const float *const *joint_rows,
            std::size_t count,
            const EnvironmentV &env) noexcept -> std::uint64_t
        {
            std::uint64_t mask = 0;
            if (joint_rows == nullptr or count == 0)
            {
                return mask;
            }

            // uint64_t can only represent 64 lanes
            const std::size_t n = std::min(count, static_cast<std::size_t>(64));

            alignas(FloatVectorAlignment) float lane_buffer[rake];
            ConfigurationBlock block;

            for (std::size_t base = 0; base < n; base += rake)
            {
                const std::size_t chunk = std::min(rake, n - base);

                for (auto joint = 0U; joint < dimension; ++joint)
                {
                    // Pack live lanes; pad the remainder by repeating the last live value
                    // so unused SIMD lanes stay numerically well-defined.
                    for (std::size_t lane = 0; lane < chunk; ++lane)
                    {
                        lane_buffer[lane] = joint_rows[joint][base + lane];
                    }
                    for (std::size_t lane = chunk; lane < rake; ++lane)
                    {
                        lane_buffer[lane] = lane_buffer[chunk - 1];
                    }
                    block[joint] = typename ConfigurationBlock::RowT(lane_buffer);
                }

                if (validate_block(block, env))
                {
                    // Entire chunk is free — accept all live lanes.
                    for (std::size_t lane = 0; lane < chunk; ++lane)
                    {
                        mask |= (std::uint64_t{1} << (base + lane));
                    }
                    continue;
                }

                // Mixed / colliding chunk — probe each live lane individually.
                for (std::size_t lane = 0; lane < chunk; ++lane)
                {
                    alignas(FloatVectorAlignment) float scalars[Configuration::num_scalars_rounded] = {};
                    for (auto joint = 0U; joint < dimension; ++joint)
                    {
                        scalars[joint] = joint_rows[joint][base + lane];
                    }
                    Configuration q(scalars);
                    if (validate_state(q, env))
                    {
                        mask |= (std::uint64_t{1} << (base + lane));
                    }
                }
            }

            return mask;
        }
    };
}  // namespace vamp::collision
