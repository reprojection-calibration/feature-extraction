# Reprojection Calibration Feature Extraction

Documentation for the feature extraction module of the [reprojection calibration](https://github.com/reprojection-calibration/reprojection) library.

## API Reference

- @ref types.hpp "Target Types"

## Releasing

The version is set in the `project()` call in `code/CMakeLists.txt`. To make a release, change that version and merge it
to `main`. Once CI passes, it creates the matching git tag and GitHub release. If the version did not change, no release
is created.
