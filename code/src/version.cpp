#include "feature_extraction/version.hpp"

// cppcheck-suppress missingInclude
#include "generated/version.hpp"

namespace reprojection::feature_extraction {

std::string_view Version() { return version; }

}  // namespace reprojection::feature_extraction
