#include "VisionTools/Matching/LayeredRTableVoteMatcher.h"

#include <QTextStream>

int main()
{
    QString error;
    if (!VisionTools::Matching::ShapeMatch::layeredRTableVoteMatcherSelfTest(&error)) {
        QTextStream(stderr) << "LayeredRTableVoteMatcherSelfTest failed: " << error << '\n';
        return 1;
    }
    QString report;
    if (!VisionTools::Matching::ShapeMatch::layeredRTableVoteMatcherBenchmark(&report)) {
        QTextStream(stderr) << "LayeredRTableVoteMatcherBenchmark failed: " << report << '\n';
        return 1;
    }
    QTextStream(stdout) << "LayeredRTableVoteMatcherSelfTest passed\n";
    QTextStream(stdout) << report << '\n';
    return 0;
}

