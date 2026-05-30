#include "VisionTools/Matching/ImagePreprocessor.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    std::cout << "Running ImagePreprocessor Phase 2 self-test..." << std::endl;
    const bool ok = VisionTools::Matching::ShapeMatch::imagePreprocessorPhase2SelfTest(&error);
    if (!ok) {
        std::cerr << error.toStdString() << std::endl;
        return 1;
    }
    std::cout << "ImagePreprocessor Phase 2 self-test OK" << std::endl;
    return 0;
}
