#include "VisionTools/Matching/NormalizedContourSequenceMatcher.h"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::normalizedContourSequenceMatcherSelfTest(&error)) {
        std::cerr << "NormalizedContourSequenceMatcherSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }
    std::cout << "NormalizedContourSequenceMatcherSelfTest OK\n";
    return 0;
}
