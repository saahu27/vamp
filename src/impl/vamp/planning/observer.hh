#pragma once

#include <cstddef>

namespace vamp::planning
{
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

    namespace detail
    {
        /**
         * Helper that records an edge-validation attempt against an observer and
         * returns the validation result unchanged. Intended for use at call sites
         * that already hold a motion/state validity bool.
         */
        template <typename Observer>
        inline constexpr auto observe_edge_validation(Observer &observer, bool valid) noexcept -> bool
        {
            observer.on_edge_validation_begin();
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
    }  // namespace detail
}  // namespace vamp::planning
