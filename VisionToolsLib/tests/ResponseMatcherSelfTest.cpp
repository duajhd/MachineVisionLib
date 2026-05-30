#include "VisionTools/Matching/ResponseMatcher.h"

#include <QString>
#include <iostream>

int main()
{
    QString errorMessage;
    if (!VisionTools::Matching::ShapeMatch::responseMatcherPhase6SelfTest(&errorMessage)) {
        std::cerr << "ResponseMatcherSelfTest failed: "
                  << errorMessage.toStdString() << std::endl;
        return 1;
    }
    return 0;
}
