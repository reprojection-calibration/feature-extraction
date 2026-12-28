#include "feature_extraction/version.hpp"

#include <gtest/gtest.h>

#include <regex>
#include <string>

using namespace reprojection;

// NOTE(Jack): We only check the format, otherwise every release would also need to change this test.
TEST(FeatureExtractionVersion, TestVersion) {
    std::string const version{feature_extraction::Version()};

    EXPECT_TRUE(std::regex_match(version, std::regex{R"(\d+\.\d+\.\d+)"})) << version;
}
