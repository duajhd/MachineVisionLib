#include "VisionTools/Matching/SoftLineMod360Matcher.h"

#include <QCoreApplication>
#include <QTextStream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::softLineMod360MatcherSelfTest(&error)) {
        QTextStream(stderr) << "SoftLineMod360MatcherSelfTest failed: " << error << '\n';
        return 1;
    }
    QString report;
    if (!VisionTools::Matching::ShapeMatch::softLineMod360Benchmark(&report)) {
        QTextStream(stderr) << "SoftLineMod360Benchmark failed: " << report << '\n';
        return 1;
    }
    QTextStream(stdout) << "SoftLineMod360MatcherSelfTest passed\n";
    QTextStream(stdout) << report << '\n';
    return 0;
}
