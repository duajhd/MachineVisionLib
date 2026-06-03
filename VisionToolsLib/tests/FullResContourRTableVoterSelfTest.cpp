#include "VisionTools/Matching/FullResContourRTableVoter.h"

#include <QTextStream>

int main()
{
    QString error;
    if (!VisionTools::Matching::ShapeMatch::fullResContourRTableVoterSelfTest(&error)) {
        QTextStream(stderr) << "FullResContourRTableVoterSelfTest failed: " << error << '\n';
        return 1;
    }
    QString report;
    if (!VisionTools::Matching::ShapeMatch::fullResContourRTableVoterBenchmark(&report)) {
        QTextStream(stderr) << "FullResContourRTableVoterBenchmark failed: " << report << '\n';
        return 1;
    }
    QTextStream(stdout) << "FullResContourRTableVoterSelfTest passed\n";
    return 0;
}
