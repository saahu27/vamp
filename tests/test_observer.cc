#include <array>
#include <cstddef>
#include <iostream>
#include <memory>

// Keep assert() active even under Release/NDEBUG so these oracle tests fail loudly.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

#include <vamp/collision/environment.hh>
#include <vamp/collision/factory.hh>
#include <vamp/planning/observer.hh>
#include <vamp/planning/rrtc.hh>
#include <vamp/planning/rrtc_settings.hh>
#include <vamp/random/halton.hh>
#include <vamp/robots/sphere.hh>
#include <vamp/vector.hh>

using Robot = vamp::robots::Sphere;
static constexpr std::size_t rake = vamp::FloatVectorWidth;
using EnvironmentInput = vamp::collision::Environment<float>;
using EnvironmentVector = vamp::collision::Environment<vamp::FloatVector<rake>>;
using RRTC = vamp::planning::RRTC<Robot, rake, Robot::resolution>;

struct CountingObserver
{
    std::size_t sampling_batches = 0;
    std::size_t samples_accepted = 0;
    std::size_t samples_rejected = 0;
    std::size_t edge_attempts = 0;
    std::size_t edge_passed = 0;
    std::size_t edge_failed = 0;
    std::size_t should_continue_polls = 0;
    std::size_t max_iterations = 0;
    bool stop = false;

    void on_sampling_batch_begin(std::size_t = 0) noexcept
    {
        ++sampling_batches;
    }

    void on_sampling_batch_end(std::size_t = 0) const noexcept
    {
    }

    void on_candidate_scan_begin(std::size_t = 0) const noexcept
    {
    }

    void on_candidate_scan_end() const noexcept
    {
    }

    void on_neighbor_sort_begin(std::size_t = 0) const noexcept
    {
    }

    void on_neighbor_sort_end() const noexcept
    {
    }

    void on_queue_sort_begin(std::size_t = 0) const noexcept
    {
    }

    void on_queue_sort_end() const noexcept
    {
    }

    void on_queue_pop() const noexcept
    {
    }

    void on_edge_validation_begin() const noexcept
    {
    }

    void on_edge_validation_end(bool = false) const noexcept
    {
    }

    void on_simplification_begin() const noexcept
    {
    }

    void on_simplification_end() const noexcept
    {
    }

    void on_recovery_begin() const noexcept
    {
    }

    void on_recovery_end() const noexcept
    {
    }

    void on_sample_accepted() noexcept
    {
        ++samples_accepted;
    }

    void on_sample_rejected() noexcept
    {
        ++samples_rejected;
    }

    void on_candidates(std::size_t) const noexcept
    {
    }

    void on_edge_validation_attempt() noexcept
    {
        ++edge_attempts;
    }

    void on_edge_validation_passed() noexcept
    {
        ++edge_passed;
    }

    void on_edge_validation_failed() noexcept
    {
        ++edge_failed;
    }

    [[nodiscard]] auto should_continue() noexcept -> bool
    {
        ++should_continue_polls;
        if (stop)
        {
            return false;
        }
        if (max_iterations > 0 and should_continue_polls > max_iterations)
        {
            return false;
        }
        return true;
    }
};

static auto make_empty_env() -> EnvironmentVector
{
    EnvironmentInput environment;
    environment.sort();
    return EnvironmentVector(environment);
}

static auto make_blocked_env() -> EnvironmentVector
{
    // Large sphere covering the origin so many samples collide, forcing planner work.
    EnvironmentInput environment;
    environment.spheres.emplace_back(vamp::collision::factory::sphere::flat(0.F, 0.F, 1.F, 1.5F));
    environment.sort();
    return EnvironmentVector(environment);
}

static void test_null_observer_default_unchanged()
{
    auto env = make_empty_env();
    auto rng_a = std::make_shared<vamp::rng::Halton<Robot>>();
    auto rng_b = std::make_shared<vamp::rng::Halton<Robot>>();

    Robot::Configuration start(std::array<float, 3>{0.F, 0.F, 1.F});
    Robot::Configuration goal(std::array<float, 3>{1.F, 1.F, 1.F});

    vamp::planning::RRTCSettings settings;
    settings.max_iterations = 200;
    settings.max_samples = 200;
    settings.range = 1.0F;
    settings.dynamic_domain = false;

    // Existing callers: no observer argument.
    auto result_default = RRTC::solve(start, goal, env, settings, rng_a);

    // Explicit NullObserver should behave identically on a fresh RNG stream.
    vamp::planning::NullObserver null_obs;
    auto result_null = RRTC::solve(start, goal, env, settings, rng_b, null_obs);

    assert(result_default.path.size() == result_null.path.size());
    assert(result_default.iterations == result_null.iterations);
    assert(not result_default.path.empty());
    std::cout << "test_null_observer_default_unchanged: OK "
              << "(path=" << result_default.path.size() << ", iters=" << result_default.iterations << ")\n";
}

static void test_custom_observer_callbacks_and_stop()
{
    auto env = make_blocked_env();
    auto rng = std::make_shared<vamp::rng::Halton<Robot>>();

    // Start/goal far apart with an obstacle in between — needs iteration work.
    Robot::Configuration start(std::array<float, 3>{-3.F, -3.F, 1.F});
    Robot::Configuration goal(std::array<float, 3>{3.F, 3.F, 1.F});

    vamp::planning::RRTCSettings settings;
    settings.max_iterations = 5000;
    settings.max_samples = 5000;
    settings.range = 0.5F;
    settings.dynamic_domain = false;

    CountingObserver observer;
    observer.max_iterations = 25;  // cooperative stop after ~25 outer polls

    auto result = RRTC::solve(start, goal, env, settings, rng, observer);

    assert(observer.should_continue_polls > 0);
    assert(observer.should_continue_polls <= observer.max_iterations + 1);
    assert(observer.edge_attempts > 0 or observer.sampling_batches > 0);
    // Stopped early — should not have burned the full iteration budget.
    assert(result.iterations <= observer.max_iterations + 1);
    std::cout << "test_custom_observer_callbacks_and_stop: OK "
              << "(polls=" << observer.should_continue_polls
              << ", batches=" << observer.sampling_batches
              << ", edge_attempts=" << observer.edge_attempts
              << ", accepted=" << observer.samples_accepted
              << ", rejected=" << observer.samples_rejected << ")\n";
}

static void test_immediate_stop()
{
    auto env = make_empty_env();
    auto rng = std::make_shared<vamp::rng::Halton<Robot>>();

    // Force the planner past the trivial straight-line by using colliding start? 
    // Instead place start==goal-distant with empty env: straight line succeeds at iter 0
    // before the loop, so use a CountingObserver that stops and a problem that enters the loop.
    // Put a wall between start and goal.
    EnvironmentInput raw;
    raw.spheres.emplace_back(vamp::collision::factory::sphere::flat(0.F, 0.F, 1.F, 0.8F));
    raw.sort();
    auto blocked = EnvironmentVector(raw);

    Robot::Configuration start(std::array<float, 3>{-2.F, 0.F, 1.F});
    Robot::Configuration goal(std::array<float, 3>{2.F, 0.F, 1.F});

    vamp::planning::RRTCSettings settings;
    settings.max_iterations = 1000;
    settings.max_samples = 1000;
    settings.range = 0.25F;
    settings.dynamic_domain = false;

    CountingObserver observer;
    observer.stop = true;  // should_continue() always false after first poll bookkeeping

    // First poll happens at loop entry — with stop=true, loop body never runs.
    // But straight-line check runs first and may fail due to the wall.
    auto result = RRTC::solve(start, goal, blocked, settings, rng, observer);
    assert(result.iterations <= 1);
    assert(observer.should_continue_polls >= 1);
    std::cout << "test_immediate_stop: OK (iters=" << result.iterations
              << ", polls=" << observer.should_continue_polls << ")\n";
}

auto main() -> int
{
    test_null_observer_default_unchanged();
    test_custom_observer_callbacks_and_stop();
    test_immediate_stop();
    std::cout << "All observer tests passed.\n";
    return 0;
}
