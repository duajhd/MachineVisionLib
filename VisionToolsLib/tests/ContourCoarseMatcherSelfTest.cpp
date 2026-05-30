#include "VisionTools/Matching/ContourCoarseMatcher.h"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::contourCoarseMatcherSelfTest(&error)) {
        std::cerr << "ContourCoarseMatcherSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }
    std::cout << "ContourCoarseMatcherSelfTest OK\n";
    return 0;
}
