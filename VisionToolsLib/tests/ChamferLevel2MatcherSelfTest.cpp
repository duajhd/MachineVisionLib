#include "VisionTools/Matching/ChamferLevel2Matcher.h"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::chamferLevel2MatcherSelfTest(&error)) {
        std::cerr << "ChamferLevel2MatcherSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }
    std::cout << "ChamferLevel2MatcherSelfTest OK\n";
    return 0;
}
