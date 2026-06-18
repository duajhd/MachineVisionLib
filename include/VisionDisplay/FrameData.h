#pragma once

#include "VisionDisplay/VisionDisplay_global.h"

#include <QByteArray>
#include <QImage>
#include <QSize>

#include <memory>

namespace VisionDisplay {

struct VISIONDISPLAY_API FrameData
{
    QImage image;
    QByteArray gray8;
    const uchar* gray8Data = nullptr;
    qsizetype gray8ByteSize = 0;
    std::shared_ptr<const void> gray8Owner;
    QSize imageSize;
    int gray8Stride = 0;
    quint64 sequence = 0;

    bool isValid() const
    {
        return !image.isNull()
            || ((!gray8.isEmpty() || (gray8Data && gray8ByteSize > 0 && gray8Owner))
                && imageSize.width() > 0
                && imageSize.height() > 0
                && gray8Stride >= imageSize.width());
    }
};

} // namespace VisionDisplay
