#include "VisionTools/Matching/ShapeMatchDebugUi.h"

#include <QCoreApplication>
#include <QString>

#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("VisionToolsPhase9SelfTest"));
    QCoreApplication::setApplicationName(QStringLiteral("ShapeMatchDebugUiSelfTest"));

    QString errorMessage;
    if (!VisionTools::Matching::ShapeMatch::shapeMatchDebugUiPhase9SelfTest(&errorMessage)) {
        std::cerr << "ShapeMatchDebugUi self-test failed: " << errorMessage.toStdString() << '\n';
        return 1;
    }

    std::cout << "ShapeMatchDebugUi self-test passed\n";
    return 0;
}
