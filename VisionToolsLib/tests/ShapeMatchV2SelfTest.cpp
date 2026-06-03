#include "VisionTools/Matching/ShapeMatchV2.h"

#include <QCoreApplication>
#include <QTextStream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    if (!VisionTools::Matching::ShapeMatchV2::shapeMatchV2SelfTest(&error)) {
        QTextStream(stderr) << "ShapeMatchV2SelfTest failed: " << error << '\n';
        return 1;
    }
    QTextStream(stdout) << "ShapeMatchV2SelfTest passed\n";
    return 0;
}
