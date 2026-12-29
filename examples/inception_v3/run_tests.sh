#!/bin/bash

set -eou pipefail

cmake -DBUILD_TESTS=ON -B build
cmake --build build

rm -rf tests/fixtures
uv run -m tests.generate_fixtures
./build/tests/test_inception_v3
