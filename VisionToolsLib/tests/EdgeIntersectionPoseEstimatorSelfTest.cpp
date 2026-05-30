#include "VisionTools/Matching/EdgeIntersectionPoseEstimator.h"

#include <QString>

#include <iostream>

int main()
{
    QString error;
    if (!VisionTools::Matching::ShapeMatch::edgeIntersectionPoseEstimatorSelfTest(&error)) {
        std::cerr << "EdgeIntersectionPoseEstimatorSelfTest failed: " << error.toStdString() << '\n';
        return 1;
    }
    std::cout << "EdgeIntersectionPoseEstimatorSelfTest OK\n";
    return 0;
}
