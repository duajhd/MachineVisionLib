#include "VisionTools/Matching/ShapeMatchSelfTest.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    const bool ok = VisionTools::Matching::ShapeMatch::shapeMatchPhase0SelfTest(&error);
    if (!ok) {
        std::cerr << error.toStdString() << std::endl;
        return 1;
    }
    std::cout << "ShapeMatch Phase 0 self-test OK" << std::endl;
    return 0;
}
