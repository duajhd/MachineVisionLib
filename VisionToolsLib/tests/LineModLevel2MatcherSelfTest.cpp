#include "VisionTools/Matching/LineModLevel2Matcher.h"

#include <QCoreApplication>
#include <QTextStream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::lineModLevel2MatcherSelfTest(&error)) {
        QTextStream(stderr) << "LineModLevel2MatcherSelfTest failed: " << error << '\n';
        return 1;
    }
    QTextStream(stdout) << "LineModLevel2MatcherSelfTest passed\n";
    return 0;
}
