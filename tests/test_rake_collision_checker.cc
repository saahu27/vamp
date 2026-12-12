#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <vector>

// Keep assert() active even under Release/NDEBUG so these oracle tests fail loudly.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

#include <vamp/collision/collision_checker.hh>
#include <vamp/collision/environment.hh>
#include <vamp/collision/factory.hh>
#include <vamp/robots/sphere.hh>
#include <vamp/vector.hh>

using Robot = vamp::robots::Sphere;
static constexpr std::size_t rake = vamp::FloatVectorWidth;
using Checker = vamp::collision::RakeCollisionChecker<Robot, rake>;
using EnvironmentInput = vamp::collision::Environment<float>;
using EnvironmentVector = vamp::collision::Environment<vamp::FloatVector<rake>>;
using Configuration = Robot::Configuration;
using ConfigurationBlock = typename Robot::template ConfigurationBlock<rake>;

static auto make_env_with_obstacle_at_origin(float radius = 0.5F) -> EnvironmentVector
{
    EnvironmentInput environment;
    environment.spheres.emplace_back(vamp::collision::factory::sphere::flat(0.F, 0.F, 1.F, radius));
    environment.sort();
    return EnvironmentVector(environment);
}

static auto make_empty_env() -> EnvironmentVector
{
    EnvironmentInput environment;
    environment.sort();
    return EnvironmentVector(environment);
}

static void test_validate_state()
{
    auto free_env = make_empty_env();
    auto blocked = make_env_with_obstacle_at_origin(0.5F);

    Configuration free_q(std::array<float, 3>{2.F, 2.F, 1.F});
    Configuration hit_q(std::array<float, 3>{0.F, 0.F, 1.F});

    assert(Checker::validate_state(free_q, free_env));
    assert(Checker::validate_state(free_q, blocked));
    assert(Checker::validate_state(hit_q, free_env));
    assert(not Checker::validate_state(hit_q, blocked));

    std::cout << "test_validate_state: OK\n";
}

static void test_validate_motion()
{
    auto blocked = make_env_with_obstacle_at_origin(0.5F);
    auto free_env = make_empty_env();

    Configuration a(std::array<float, 3>{-2.F, 0.F, 1.F});
    Configuration b(std::array<float, 3>{2.F, 0.F, 1.F});
    Configuration c(std::array<float, 3>{-2.F, 2.F, 1.F});
    Configuration d(std::array<float, 3>{2.F, 2.F, 1.F});

    assert(Checker::validate_motion(a, b, free_env));
    assert(not Checker::validate_motion(a, b, blocked));  // through origin obstacle
    assert(Checker::validate_motion(c, d, blocked));      // above the obstacle

    std::cout << "test_validate_motion: OK\n";
}

static void test_validate_block()
{
    auto blocked = make_env_with_obstacle_at_origin(0.5F);
    auto free_env = make_empty_env();

    ConfigurationBlock free_block;
    ConfigurationBlock hit_block;
    for (auto j = 0U; j < Robot::dimension; ++j)
    {
        // Free: all lanes at (2,2,1)
        alignas(vamp::FloatVectorAlignment) float free_lane[rake];
        alignas(vamp::FloatVectorAlignment) float hit_lane[rake];
        for (std::size_t lane = 0; lane < rake; ++lane)
        {
            const float free_vals[3] = {2.F, 2.F, 1.F};
            const float hit_vals[3] = {0.F, 0.F, 1.F};
            free_lane[lane] = free_vals[j];
            hit_lane[lane] = hit_vals[j];
        }
        free_block[j] = typename ConfigurationBlock::RowT(free_lane);
        hit_block[j] = typename ConfigurationBlock::RowT(hit_lane);
    }

    assert(Checker::validate_block(free_block, free_env));
    assert(Checker::validate_block(free_block, blocked));
    assert(Checker::validate_block(hit_block, free_env));
    assert(not Checker::validate_block(hit_block, blocked));

    std::cout << "test_validate_block: OK\n";
}

static auto pack_soa(const std::vector<std::array<float, 3>> &configs)
    -> std::tuple<std::vector<std::vector<float>>, std::vector<const float *>>
{
    std::vector<std::vector<float>> rows(3);
    for (auto j = 0U; j < 3; ++j)
    {
        rows[j].resize(configs.size());
        for (std::size_t i = 0; i < configs.size(); ++i)
        {
            rows[j][i] = configs[i][j];
        }
    }
    std::vector<const float *> ptrs(3);
    for (auto j = 0U; j < 3; ++j)
    {
        ptrs[j] = rows[j].data();
    }
    return {std::move(rows), std::move(ptrs)};
}

static void test_validate_batch_soa_mask()
{
    auto blocked = make_env_with_obstacle_at_origin(0.5F);
    auto free_env = make_empty_env();

    // --- all free ---
    {
        std::vector<std::array<float, 3>> configs;
        for (std::size_t i = 0; i < rake + 3; ++i)  // > rake (partial + full chunks)
        {
            configs.push_back({2.F + 0.01F * static_cast<float>(i), 2.F, 1.F});
        }
        auto [rows, ptrs] = pack_soa(configs);
        const auto mask = Checker::validate_batch_soa_mask(ptrs.data(), configs.size(), blocked);
        const std::uint64_t expected = (configs.size() >= 64)
                                           ? ~std::uint64_t{0}
                                           : ((std::uint64_t{1} << configs.size()) - 1U);
        assert(mask == expected);
        std::cout << "test_validate_batch_soa_mask all-free (>" << rake << "): OK mask=0x" << std::hex
                  << mask << std::dec << "\n";
    }

    // --- all colliding ---
    {
        std::vector<std::array<float, 3>> configs;
        for (std::size_t i = 0; i < rake - 1; ++i)  // partial chunk < rake
        {
            configs.push_back({0.01F * static_cast<float>(i), 0.F, 1.F});
        }
        auto [rows, ptrs] = pack_soa(configs);
        const auto mask = Checker::validate_batch_soa_mask(ptrs.data(), configs.size(), blocked);
        assert(mask == 0);
        std::cout << "test_validate_batch_soa_mask all-colliding (<" << rake << "): OK\n";
    }

    // --- mixed lanes ---
    {
        std::vector<std::array<float, 3>> configs = {
            {0.F, 0.F, 1.F},    // collide
            {3.F, 3.F, 1.F},    // free
            {0.1F, 0.F, 1.F},   // collide
            {4.F, -4.F, 1.F},   // free
        };
        // Pad to exactly rake for a full mixed block, then add 2 more for a partial second chunk.
        while (configs.size() < rake)
        {
            configs.push_back({5.F, 5.F, 1.F});  // free padding
        }
        configs.push_back({0.F, 0.F, 1.F});  // collide in second chunk
        configs.push_back({6.F, 6.F, 1.F});  // free in second chunk

        auto [rows, ptrs] = pack_soa(configs);
        const auto mask = Checker::validate_batch_soa_mask(ptrs.data(), configs.size(), blocked);

        auto expect_bit = [&](std::size_t i, bool free) {
            const bool bit = (mask >> i) & 1U;
            assert(bit == free);
        };

        expect_bit(0, false);
        expect_bit(1, true);
        expect_bit(2, false);
        expect_bit(3, true);
        for (std::size_t i = 4; i < rake; ++i)
        {
            expect_bit(i, true);
        }
        expect_bit(rake, false);
        expect_bit(rake + 1, true);

        // Sanity: empty env accepts everything in this batch.
        const auto free_mask =
            Checker::validate_batch_soa_mask(ptrs.data(), configs.size(), free_env);
        const std::uint64_t all_free = (std::uint64_t{1} << configs.size()) - 1U;
        if (free_mask != all_free)
        {
            std::cerr << "expected all-free mask 0x" << std::hex << all_free << " got 0x" << free_mask
                      << std::dec << "\n";
            assert(false);
        }

        std::cout << "test_validate_batch_soa_mask mixed: OK mask=0x" << std::hex << mask << std::dec
                  << "\n";
    }

    // --- empty / null ---
    {
        assert(Checker::validate_batch_soa_mask(nullptr, 0, blocked) == 0);
        const float *dummy[3] = {nullptr, nullptr, nullptr};
        assert(Checker::validate_batch_soa_mask(dummy, 0, blocked) == 0);
        std::cout << "test_validate_batch_soa_mask empty: OK\n";
    }
}

auto main() -> int
{
    test_validate_state();
    test_validate_motion();
    test_validate_block();
    test_validate_batch_soa_mask();
    std::cout << "All RakeCollisionChecker tests passed.\n";
    return 0;
}
