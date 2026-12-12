#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <vamp/utils.hh>
#include <vamp/vector.hh>
#include <vamp/collision/environment.hh>
#include <vamp/planning/observer.hh>

namespace vamp::planning
{
    template <std::size_t n, std::size_t... I>
    inline constexpr auto generate_percents(std::index_sequence<I...>) -> std::array<float, n>
    {
        return {(static_cast<void>(I), static_cast<float>(I + 1) / static_cast<float>(n))...};
    }

    template <std::size_t n>
    struct Percents
    {
        inline static constexpr auto percents = generate_percents<n>(std::make_index_sequence<n>());
    };

    namespace detail
    {
        template <typename Obs, typename = void>
        struct attempt_token_type_of
        {
            using type = EmptyToken;
        };

        template <typename Obs>
        struct attempt_token_type_of<Obs, std::void_t<typename Obs::attempt_token_type>>
        {
            using type = typename Obs::attempt_token_type;
        };

        template <typename Obs>
        using attempt_token_t = typename attempt_token_type_of<Obs>::type;

        template <typename Obs, typename = void>
        struct has_on_edge_validation_complete : std::false_type
        {
        };

        template <typename Obs>
        struct has_on_edge_validation_complete<
            Obs,
            std::void_t<decltype(std::declval<Obs &>().on_edge_validation_complete(
                std::declval<attempt_token_t<Obs>>(),
                float{},
                std::uint32_t{},
                std::uint32_t{},
                std::uint32_t{},
                std::uint8_t{},
                std::uint16_t{},
                bool{},
                EdgeOutcome{},
                EdgeMetadata{}))>> : std::true_type
        {
        };

        template <typename Observer>
        inline constexpr bool edge_detail_hooks_v =
            observer_is_active_v<Observer> && has_on_edge_validation_complete<Observer>::value;

        template <typename Observer>
        inline constexpr auto start_edge_attempt(Observer &observer) noexcept -> attempt_token_t<Observer>
        {
            if constexpr (edge_detail_hooks_v<Observer>)
            {
                using BeginResult = decltype(observer.on_edge_validation_begin());
                if constexpr (std::is_void_v<BeginResult>)
                {
                    observer.on_edge_validation_begin();
                    return attempt_token_t<Observer>{};
                }
                else
                {
                    return observer.on_edge_validation_begin();
                }
            }
            else
            {
                (void)observer;
                return attempt_token_t<Observer>{};
            }
        }
    }  // namespace detail

    template <typename Robot, std::size_t rake, std::size_t resolution, typename Observer = NullObserver>
    inline constexpr auto validate_vector(
        const typename Robot::Configuration &start,
        const typename Robot::Configuration &vector,
        float distance,
        const collision::Environment<FloatVector<rake>> &environment,
        Observer &observer,
        [[maybe_unused]] EdgeMetadata meta = {}) noexcept -> bool
    {
        [[maybe_unused]] auto attempt_token = detail::start_edge_attempt(observer);

        // TODO: Fix use of reinterpret_cast in pack() so that this can be constexpr
        const auto percents = FloatVector<rake>(Percents<rake>::percents);

        typename Robot::template ConfigurationBlock<rake> block;

        // HACK: broadcast() implicitly assumes that the rake is exactly VectorWidth
        for (auto i = 0U; i < Robot::dimension; ++i)
        {
            block[i] = start.broadcast(i) + (vector.broadcast(i) * percents);
        }

        const std::size_t n = std::max(std::ceil(distance / static_cast<float>(rake) * resolution), 1.F);

        bool valid = (environment.attachments) ? Robot::template fkcc_attach<rake>(environment, block) :
                                                 Robot::template fkcc<rake>(environment, block);
        if (not valid or n == 1)
        {
            if constexpr (detail::edge_detail_hooks_v<Observer>)
            {
                observer.on_edge_validation_complete(
                    attempt_token,
                    distance,
                    static_cast<std::uint32_t>(n),
                    1U,
                    valid ? std::numeric_limits<std::uint32_t>::max() : 0U,
                    static_cast<std::uint8_t>(rake),
                    static_cast<std::uint16_t>(resolution),
                    static_cast<bool>(environment.attachments),
                    valid ? EdgeOutcome::Valid : EdgeOutcome::Invalid,
                    meta);
            }
            else
            {
                (void)observer;
                (void)meta;
            }
            return valid;
        }

        const auto backstep = vector / (rake * n);
        for (auto i = 1U; i < n; ++i)
        {
            for (auto j = 0U; j < Robot::dimension; ++j)
            {
                block[j] = block[j] - backstep.broadcast(j);
            }

            bool valid = (environment.attachments) ? Robot::template fkcc_attach<rake>(environment, block) :
                                                     Robot::template fkcc<rake>(environment, block);
            if (not valid)
            {
                if constexpr (detail::edge_detail_hooks_v<Observer>)
                {
                    observer.on_edge_validation_complete(
                        attempt_token,
                        distance,
                        static_cast<std::uint32_t>(n),
                        static_cast<std::uint32_t>(i + 1U),
                        static_cast<std::uint32_t>(i),
                        static_cast<std::uint8_t>(rake),
                        static_cast<std::uint16_t>(resolution),
                        static_cast<bool>(environment.attachments),
                        EdgeOutcome::Invalid,
                        meta);
                }
                return false;
            }
        }

        if constexpr (detail::edge_detail_hooks_v<Observer>)
        {
            observer.on_edge_validation_complete(
                attempt_token,
                distance,
                static_cast<std::uint32_t>(n),
                static_cast<std::uint32_t>(n),
                std::numeric_limits<std::uint32_t>::max(),
                static_cast<std::uint8_t>(rake),
                static_cast<std::uint16_t>(resolution),
                static_cast<bool>(environment.attachments),
                EdgeOutcome::Valid,
                meta);
        }
        return true;
    }

    template <typename Robot, std::size_t rake, std::size_t resolution>
    inline constexpr auto validate_vector(
        const typename Robot::Configuration &start,
        const typename Robot::Configuration &vector,
        float distance,
        const collision::Environment<FloatVector<rake>> &environment) -> bool
    {
        NullObserver observer{};
        return validate_vector<Robot, rake, resolution>(start, vector, distance, environment, observer);
    }

    template <typename Robot, std::size_t rake, std::size_t resolution, typename Observer = NullObserver>
    inline constexpr auto validate_motion(
        const typename Robot::Configuration &start,
        const typename Robot::Configuration &goal,
        const collision::Environment<FloatVector<rake>> &environment,
        Observer &observer,
        EdgeMetadata meta = {}) noexcept -> bool
    {
        auto vector = goal - start;
        return validate_vector<Robot, rake, resolution>(
            start, vector, vector.l2_norm(), environment, observer, meta);
    }

    template <typename Robot, std::size_t rake, std::size_t resolution>
    inline constexpr auto validate_motion(
        const typename Robot::Configuration &start,
        const typename Robot::Configuration &goal,
        const collision::Environment<FloatVector<rake>> &environment) -> bool
    {
        auto vector = goal - start;
        return validate_vector<Robot, rake, resolution>(start, vector, vector.l2_norm(), environment);
    }
}  // namespace vamp::planning
