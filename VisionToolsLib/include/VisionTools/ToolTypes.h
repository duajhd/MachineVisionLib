#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QString>

namespace VisionTools {

enum class ToolRunState
{
    NotRun,
    Accept,
    Warning,
    Error
};

struct VISIONTOOLS_API ToolRunStatus
{
    ToolRunState state = ToolRunState::NotRun;
    QString message;
    int code = 0;
    double elapsedMs = 0.0;

    bool ok() const { return state == ToolRunState::Accept || state == ToolRunState::Warning; }
};

} // namespace VisionTools
