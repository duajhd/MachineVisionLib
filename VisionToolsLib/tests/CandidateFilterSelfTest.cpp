#include "VisionTools/Matching/CandidateFilter.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    std::cout << "Running CandidateFilter Phase 4 self-test..." << std::endl;
    const bool ok = VisionTools::Matching::ShapeMatch::candidateFilterPhase4SelfTest(&error);
    if (!ok) {
        std::cerr << error.toStdString() << std::endl;
        return 1;
    }
    std::cout << "CandidateFilter Phase 4 self-test OK" << std::endl;
    return 0;
}
