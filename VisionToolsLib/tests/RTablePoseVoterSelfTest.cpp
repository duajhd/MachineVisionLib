#include "VisionTools/Matching/RTablePoseVoter.h"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatch::rTablePoseVoterSelfTest(&error)) {
        std::cerr << "RTablePoseVoterSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }
    std::cout << "RTablePoseVoterSelfTest OK\n";
    return 0;
}
