#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QString>

namespace VisionTools::Matching::ShapeMatch {

VISIONTOOLS_API bool shapeMatchPhase0SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch
