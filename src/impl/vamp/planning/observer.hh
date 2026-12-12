#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace vamp::planning
{
    /**
     * Semantic context for an edge-validation attempt. Shared with downstream
     * profilers so they can attribute Search vs Connection vs Rewiring work.
     */
    enum class EdgeContext : std::uint8_t
    {
        Search = 0,
        Connection = 1,
        Rewiring = 2,
        Simplification = 3,
        Diagnostic = 4
    };

    enum class EdgeOutcome : std::uint8_t
    {
        Valid = 0,
        Invalid = 1,
        Aborted = 2
    };

    /**
     * Discrete planner phases for PhaseScope timing. Self-contained (no
     * external profiling headers) so installed vamp::vamp consumers can
     * retire header overlays.
     */
    enum class PhaseId : std::uint8_t
    {
        Sampling = 0,
        NearestNeighbor = 1,
        EdgeValidation = 2,
        GraphUpdate = 3,
        Simplification = 4,
        Recovery = 5,
        SolveTotal = 6,
        SetupAndInit = 7,
        CandidateScan = 8,
        NeighborSort = 9,
        QueueSortAndPop = 10,
        SamplingBatch = 11,
        IndexInsert = 12,
        PathRecovery = 13,
        PathSimplification = 14,
        TimeParameterization = 15,
        _Count = 16
    };

    struct EdgeMetadata
    {
        std::uint32_t source_node_id = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t target_node_id = std::numeric_limits<std::uint32_t>::max();
        EdgeContext context = EdgeContext::Search;
    };

    struct EdgeAttemptToken
    {
        std::uint64_t attempt_id = 0;
        std::uint64_t start_ticks = 0;
        bool record_sampled = false;
        bool timing_active = false;
    };

    namespace detail
    {
        struct EmptyToken
        {
        };

        template <typename Obs, typename = void>
        struct has_active_flag : std::false_type
        {
        };

        template <typename Obs>
        struct has_active_flag<Obs, std::void_t<decltype(Obs::active)>> : std::true_type
        {
        };

        template <typename Obs, typename = void>
        struct has_is_active_flag : std::false_type
        {
        };

        template <typename Obs>
        struct has_is_active_flag<Obs, std::void_t<decltype(Obs::is_active)>> : std::true_type
        {
        };

        /**
         * An observer is active unless it explicitly opts out with
         * `active == false` or `is_active == false`. Custom observers that
         * omit both flags remain active so existing instrumentation keeps
         * working.
         */
        template <typename Obs>
        inline constexpr bool observer_is_active_v = []() constexpr -> bool
        {
            if constexpr (has_active_flag<Obs>::value)
            {
                if constexpr (!Obs::active)
                {
                    return false;
                }
            }
            if constexpr (has_is_active_flag<Obs>::value)
            {
                if constexpr (!Obs::is_active)
                {
                    return false;
                }
            }
            return true;
        }();

        template <typename Obs>
        struct observer_is_active : std::bool_constant<observer_is_active_v<Obs>>
        {
        };

        template <typename Result, typename = void>
        struct has_optional_value : std::false_type
        {
        };

        template <typename Result>
        struct has_optional_value<Result, std::void_t<decltype(std::declval<const Result &>().has_value())>>
            : std::true_type
        {
        };

        template <typename Result, typename = void>
        struct has_size_method : std::false_type
        {
        };

        template <typename Result>
        struct has_size_method<Result, std::void_t<decltype(std::declval<const Result &>().size())>>
            : std::true_type
        {
        };

        template <typename Result>
        inline constexpr auto nn_result_count(const Result &result) noexcept -> std::size_t
        {
            if constexpr (has_optional_value<Result>::value)
            {
                return result ? std::size_t{1} : std::size_t{0};
            }
            else if constexpr (has_size_method<Result>::value)
            {
                return static_cast<std::size_t>(result.size());
            }
            else if constexpr (std::is_integral_v<std::decay_t<Result>>)
            {
                return static_cast<std::size_t>(result);
            }
            else
            {
                (void)result;
                return std::size_t{1};
            }
        }

        template <typename Obs, typename = void>
        struct phase_timing_enabled_flag : std::false_type
        {
        };

        template <typename Obs>
        struct phase_timing_enabled_flag<Obs, std::void_t<decltype(Obs::phase_timing_enabled)>>
            : std::bool_constant<Obs::phase_timing_enabled>
        {
        };
    }  // namespace detail

    // Re-export trait at planning-namespace scope for overlay-compatible clients.
    template <typename Obs>
    using observer_is_active = detail::observer_is_active<Obs>;

    /**
     * Default compile-time observer for planner instrumentation.
     *
     * All hooks are empty `constexpr`/`inline` `noexcept` methods so that, when
     * used as the default `Observer` template argument, a conforming compiler
     * produces zero branches, zero allocations, and zero extra instructions.
     *
     * Custom observers may override any subset of these hooks. Cooperative
     * termination is requested by returning `false` from `should_continue()`,
     * which planners poll only at outer iteration boundaries (never by throwing).
     */
    struct NullObserver
    {
        using attempt_token_type = detail::EmptyToken;

        static constexpr bool active = false;
        static constexpr bool is_active = false;
        static constexpr bool phase_timing_enabled = false;
        static constexpr bool edge_records_enabled = false;

        // Phase lifecycle -----------------------------------------------------
        constexpr void on_sampling_batch_begin(std::size_t /*batch_size*/ = 0) const noexcept
        {
        }

        constexpr void on_sampling_batch_end(std::size_t /*accepted*/ = 0) const noexcept
        {
        }

        constexpr void on_candidate_scan_begin(std::size_t /*candidate_count*/ = 0) const noexcept
        {
        }

        constexpr void on_candidate_scan_end() const noexcept
        {
        }

        constexpr void on_neighbor_sort_begin(std::size_t /*neighbor_count*/ = 0) const noexcept
        {
        }

        constexpr void on_neighbor_sort_end() const noexcept
        {
        }

        constexpr void on_queue_sort_begin(std::size_t /*queue_size*/ = 0) const noexcept
        {
        }

        constexpr void on_queue_sort_end() const noexcept
        {
        }

        constexpr void on_queue_pop() const noexcept
        {
        }

        constexpr void on_edge_validation_begin() const noexcept
        {
        }

        constexpr void on_edge_validation_end(bool /*passed*/ = false) const noexcept
        {
        }

        constexpr void on_nn_query_begin(std::size_t /*tree_size*/ = 0) const noexcept
        {
        }

        constexpr void on_nn_query_end(std::size_t /*result_count*/ = 1) const noexcept
        {
        }

        constexpr void on_simplification_begin() const noexcept
        {
        }

        constexpr void on_simplification_end() const noexcept
        {
        }

        constexpr void on_recovery_begin() const noexcept
        {
        }

        constexpr void on_recovery_end() const noexcept
        {
        }

        // Counter hooks -------------------------------------------------------
        constexpr void on_sample_accepted() const noexcept
        {
        }

        constexpr void on_sample_rejected() const noexcept
        {
        }

        constexpr void on_candidates(std::size_t /*count*/) const noexcept
        {
        }

        constexpr void on_edge_validation_attempt() const noexcept
        {
        }

        constexpr void on_edge_validation_passed() const noexcept
        {
        }

        constexpr void on_edge_validation_failed() const noexcept
        {
        }

        // Cooperative termination ---------------------------------------------
        [[nodiscard]] constexpr auto should_continue() const noexcept -> bool
        {
            return true;
        }
    };

    /**
     * Opt-in cooperative stop for OMPL PTC (and similar). Observers that set
     * `cooperative_stop = true` must provide `should_continue() noexcept`.
     */
    template <class Obs, class = void>
    struct observer_cooperative_stop : std::false_type
    {
    };

    template <class Obs>
    struct observer_cooperative_stop<Obs, std::void_t<decltype(Obs::cooperative_stop)>>
        : std::bool_constant<Obs::cooperative_stop>
    {
    };

    /**
     * RAII scope guard for coarse phase timing; compiles to an empty no-op when
     * `Observer::phase_timing_enabled` is false (or absent / false on NullObserver).
     */
    template <
        class Observer,
        PhaseId Phase,
        bool Enabled = detail::phase_timing_enabled_flag<Observer>::value>
    struct PhaseScope
    {
        explicit constexpr PhaseScope([[maybe_unused]] Observer &obs) noexcept
        {
        }
    };

    template <class Observer, PhaseId Phase>
    struct PhaseScope<Observer, Phase, true>
    {
        explicit inline PhaseScope(Observer &obs) noexcept
          : obs_(obs), start_ticks_(obs.on_phase_begin(Phase))
        {
        }

        inline ~PhaseScope() noexcept
        {
            obs_.on_phase_end(Phase, start_ticks_);
        }

        PhaseScope(const PhaseScope &) = delete;
        auto operator=(const PhaseScope &) -> PhaseScope & = delete;

      private:
        Observer &obs_;
        std::uint64_t start_ticks_;
    };

    namespace detail
    {
        /**
         * Wrap edge validation so `on_edge_validation_begin()` runs *before*
         * the validation work (fixing the evaluation-order / zero-span bug).
         * Inactive observers (`NullObserver`) compile to a direct `work()` call.
         */
        template <typename Observer, typename Work>
        inline constexpr auto observe_edge_validation(Observer &observer, Work &&work) noexcept(
            noexcept(std::declval<Work &&>()())) -> bool
        {
            if constexpr (!observer_is_active_v<Observer>)
            {
                return static_cast<bool>(std::forward<Work>(work)());
            }
            else
            {
                observer.on_edge_validation_begin();
                const bool valid = static_cast<bool>(std::forward<Work>(work)());
                observer.on_edge_validation_attempt();
                if (valid)
                {
                    observer.on_edge_validation_passed();
                }
                else
                {
                    observer.on_edge_validation_failed();
                }
                observer.on_edge_validation_end(valid);
                return valid;
            }
        }

        /**
         * Wrap a nearest-neighbor query so begin/end span the actual lookup.
         * Inactive observers compile to a direct `work()` call.
         */
        template <typename Observer, typename Work>
        inline decltype(auto) observe_nn_query(
            Observer &observer,
            std::size_t tree_size,
            Work &&work) noexcept(noexcept(std::declval<Work &&>()()))
        {
            if constexpr (!observer_is_active_v<Observer>)
            {
                return std::forward<Work>(work)();
            }
            else
            {
                observer.on_nn_query_begin(tree_size);
                decltype(auto) result = std::forward<Work>(work)();
                observer.on_nn_query_end(nn_result_count(result));
                return result;
            }
        }
    }  // namespace detail
}  // namespace vamp::planning
