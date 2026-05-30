#include "VisionTools/Matching/PoseRefiner.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    const bool ok = VisionTools::Matching::ShapeMatch::poseRefinerPhase7SelfTest(&error);
    if (!ok) {
        std::cerr << "PoseRefinerSelfTest failed: " << error.toStdString() << std::endl;
        return 1;
    }
    return 0;
}
