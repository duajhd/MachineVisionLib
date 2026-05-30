#include "VisionTools/Matching/MatchFinalizer.h"

#include <QString>

#include <iostream>

int main()
{
    QString errorMessage;
    if (!VisionTools::Matching::ShapeMatch::matchFinalizerPhase8SelfTest(&errorMessage)) {
        std::cerr << "MatchFinalizer self-test failed: " << errorMessage.toStdString() << '\n';
        return 1;
    }

    std::cout << "MatchFinalizer self-test passed\n";
    return 0;
}
