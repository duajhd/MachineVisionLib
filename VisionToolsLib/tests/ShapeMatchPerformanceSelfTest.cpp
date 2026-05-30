#include "VisionTools/Matching/ShapeMatchPerformance.h"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);

    QString error;
    if (!VisionTools::Matching::ShapeMatch::shapeMatchPerformancePhase10SelfTest(&error)) {
        std::cerr << "ShapeMatchPerformanceSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }

    std::cout << "ShapeMatchPerformanceSelfTest passed\n";
    return 0;
}
