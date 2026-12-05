#pragma once
// The team tests open and load index files on: three workers, so the loaders' parallel paths run.
#include "exec/team.hpp"

namespace mars::test {
inline const exec::team& loading_team() {
    static const exec::team team(3);
    return team;
}
}  // namespace mars::test
