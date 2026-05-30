#include "VisionTools/Matching/RoiEdgeExtractor.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    std::cout << "Running RoiEdgeExtractor Phase 5 self-test..." << std::endl;
    const bool ok = VisionTools::Matching::ShapeMatch::roiEdgeExtractorPhase5SelfTest(&error);
    if (!ok) {
        std::cerr << error.toStdString() << std::endl;
        return 1;
    }
    std::cout << "RoiEdgeExtractor Phase 5 self-test OK" << std::endl;
    return 0;
}
