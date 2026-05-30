#include "VisionTools/Matching/TemplateBuilder.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    std::cout << "Running TemplateBuilder Phase 1 self-test..." << std::endl;
    const bool ok = VisionTools::Matching::ShapeMatch::templateBuilderPhase1SelfTest(&error);
    if (!ok) {
        std::cerr << error.toStdString() << std::endl;
        return 1;
    }
    std::cout << "TemplateBuilder Phase 1 self-test OK" << std::endl;
    return 0;
}
