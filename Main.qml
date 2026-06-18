import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import VisionDisplay

Window {
    width: 1400
    height: 860
    visible: true
    color: "#202327"
    title: qsTr("Vision Display")

    readonly property bool enableShapeMatchUi: true
    readonly property bool enableFindToolsUi: false

    function shapeTemplateParams() {
        return {
            thresholdMode: thresholdModeBox.currentIndex,
            thresholdLow: Number(thresholdLowField.text),
            thresholdHigh: Number(thresholdHighField.text),
            invert: invertThresholdCheck.checked,
            keepLargestForegroundRegion: largestRegionCheck.checked,
            morphOpenSize: Number(morphOpenField.text),
            morphCloseSize: Number(morphCloseField.text),
            cannyLow: Number(cannyLowField.text),
            cannyHigh: Number(cannyHighField.text),
            gaussianSigma: Number(gaussianSigmaField.text),
            minContourLength: Number(minContourLengthField.text),
            minEdgePointCount: Number(minEdgePointCountField.text),
            angleStartDeg: Number(angleStartField.text),
            angleEndDeg: Number(angleEndField.text)
        }
    }

    function grayMatchMinScore() { return Number(grayMatchMinScoreField.text) }
    function grayMatchStepX() { return Number(grayMatchStepXField.text) }
    function grayMatchStepY() { return Number(grayMatchStepYField.text) }
    function grayMatchTopK() { return Number(grayMatchTopKField.text) }

    function findMinResponse() { return Number(findMinResponseField.text) }
    function findCaliperCount() { return Number(findCaliperCountField.text) }
    function findProjectionWidth() { return Number(findProjectionWidthField.text) }
    function findSearchLength() { return Number(findSearchLengthField.text) }

    Column {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            width: parent.width
            height: 56
            color: "#2b3036"

            Row {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 8

                Button {
                    text: "Load Image"
                    onClicked: imageFileDialog.open()
                }

                Button {
                    text: "Load GT"
                    visible: enableShapeMatchUi || enableFindToolsUi
                    onClicked: groundTruthFileDialog.open()
                }

                Button {
                    text: "Reset Image"
                    onClicked: integratedController.resetImage()
                }

                Button {
                    text: "Edit Template ROI"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.showEditableShapeTemplateRoi()
                }

                Button {
                    text: "Build Shape Template"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.buildShapeTemplateFromCurrentModelRoiWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Create Gray Template"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.buildGrayTemplateFromCurrentModelRoi()
                }

                Button {
                    text: "Build Model V2"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.buildShapeTemplateV2FromCurrentModelRoiWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Run Coarse Match"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.runCoarseShapeMatchWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Run Gray Template Match"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.runGrayTemplateMatch(grayMatchMinScore(),
                                                                         grayMatchStepX(),
                                                                         grayMatchStepY(),
                                                                         grayMatchTopK(),
                                                                         grayMatchSubpixelCheck.checked)
                }

                Button {
                    text: "Run Coarse Match V2"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.runCoarseShapeMatchV2WithParams(shapeTemplateParams())
                }

                Button {
                    text: "Clear"
                    visible: enableShapeMatchUi
                    onClicked: integratedController.clearShapeMatchGraphics()
                }

                Button {
                    text: "Circle Image"
                    visible: enableFindToolsUi
                    onClicked: integratedController.generateCircleTestImage()
                }

                Button {
                    text: "Ellipse Image"
                    visible: enableFindToolsUi
                    onClicked: integratedController.resetEllipseImage()
                }

                Button {
                    text: "Find Line"
                    visible: enableFindToolsUi
                    onClicked: integratedController.runFindLineWithParams(findPolarityBox.currentIndex,
                                                                          findMinResponse(),
                                                                          findLineDirectionBox.currentIndex,
                                                                          findCaliperCount(),
                                                                          findProjectionWidth(),
                                                                          findSearchLength())
                }

                Button {
                    text: "Find Circle"
                    visible: enableFindToolsUi
                    onClicked: integratedController.runFindCircleWithParams(findPolarityBox.currentIndex,
                                                                            findMinResponse(),
                                                                            findCircleDirectionBox.currentIndex,
                                                                            findCaliperCount(),
                                                                            findProjectionWidth(),
                                                                            findSearchLength())
                }

                Button {
                    text: "Find Ellipse"
                    visible: enableFindToolsUi
                    onClicked: integratedController.runFindEllipseWithParams(findPolarityBox.currentIndex,
                                                                             findMinResponse(),
                                                                             findEllipseDirectionBox.currentIndex,
                                                                             findCaliperCount(),
                                                                             findProjectionWidth(),
                                                                             findSearchLength(),
                                                                             findEllipseLossBox.currentText)
                }

                Button {
                    text: "Clear Tools"
                    visible: enableFindToolsUi
                    onClicked: integratedController.clearToolGraphics()
                }

                Label {
                    width: parent.width - (enableShapeMatchUi ? 1280 : 720)
                    height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    color: "#e8edf2"
                    text: integratedController.status
                }
            }
        }

        Row {
            width: parent.width
            height: parent.height - 56

            Rectangle {
                width: 300
                height: parent.height
                color: "#252a30"

                ScrollView {
                    anchors.fill: parent
                    anchors.margins: 12
                    contentWidth: availableWidth

                    Column {
                        width: parent.width
                        spacing: 10

                        Column {
                            width: parent.width
                            spacing: 10
                            visible: enableFindToolsUi

                            Label {
                                width: parent.width
                                text: "Find Tools"
                                color: "#f0f4f8"
                                font.pixelSize: 15
                                font.bold: true
                            }

                            Label { text: "Polarity"; color: "#cfd6de" }
                            ComboBox {
                                id: findPolarityBox
                                width: parent.width
                                model: ["DarkToLight", "LightToDark", "Any"]
                                currentIndex: 2
                            }

                            Label { text: "Min edge response"; color: "#cfd6de" }
                            TextField {
                                id: findMinResponseField
                                width: parent.width
                                text: "5.0"
                                inputMethodHints: Qt.ImhFormattedNumbersOnly
                            }

                            Label { text: "Calipers"; color: "#cfd6de" }
                            Row {
                                width: parent.width
                                spacing: 8
                                TextField {
                                    id: findCaliperCountField
                                    width: (parent.width - parent.spacing) / 2
                                    text: "48"
                                    inputMethodHints: Qt.ImhDigitsOnly
                                    validator: IntValidator { bottom: 2; top: 512 }
                                }
                                TextField {
                                    id: findProjectionWidthField
                                    width: (parent.width - parent.spacing) / 2
                                    text: "48"
                                    inputMethodHints: Qt.ImhFormattedNumbersOnly
                                }
                            }

                            Label { text: "Search length"; color: "#cfd6de" }
                            TextField {
                                id: findSearchLengthField
                                width: parent.width
                                text: "120"
                                inputMethodHints: Qt.ImhFormattedNumbersOnly
                            }

                            Label { text: "FindLine direction"; color: "#cfd6de" }
                            ComboBox {
                                id: findLineDirectionBox
                                width: parent.width
                                model: ["TopToBottom", "BottomToTop", "LeftToRight", "RightToLeft"]
                                currentIndex: 0
                            }

                            Label { text: "FindCircle direction"; color: "#cfd6de" }
                            ComboBox {
                                id: findCircleDirectionBox
                                width: parent.width
                                model: ["Inward", "Outward"]
                                currentIndex: 1
                            }

                            Label { text: "FindEllipse direction"; color: "#cfd6de" }
                            ComboBox {
                                id: findEllipseDirectionBox
                                width: parent.width
                                model: ["OutsideToInside", "InsideToOutside"]
                                currentIndex: 0
                            }

                            Label { text: "FindEllipse loss"; color: "#cfd6de" }
                            ComboBox {
                                id: findEllipseLossBox
                                width: parent.width
                                model: ["Huber", "Tukey", "None"]
                                currentIndex: 0
                            }

                            Button {
                                width: parent.width
                                text: "Generate Circle Image"
                                onClicked: integratedController.generateCircleTestImage()
                            }

                            Button {
                                width: parent.width
                                text: "Create Circle Calipers"
                                onClicked: integratedController.createFindCircleCalipers()
                            }

                            Button {
                                width: parent.width
                                text: "Run Find Circle"
                                onClicked: integratedController.runFindCircleWithParams(findPolarityBox.currentIndex,
                                                                                        findMinResponse(),
                                                                                        findCircleDirectionBox.currentIndex,
                                                                                        findCaliperCount(),
                                                                                        findProjectionWidth(),
                                                                                        findSearchLength())
                            }

                            Button {
                                width: parent.width
                                text: "Run Circle Regression"
                                onClicked: integratedController.runFindCircleRegression()
                            }

                            Button {
                                width: parent.width
                                text: "Run Find Line"
                                onClicked: integratedController.runFindLineWithParams(findPolarityBox.currentIndex,
                                                                                      findMinResponse(),
                                                                                      findLineDirectionBox.currentIndex,
                                                                                      findCaliperCount(),
                                                                                      findProjectionWidth(),
                                                                                      findSearchLength())
                            }

                            Button {
                                width: parent.width
                                text: "Generate Ellipse Image"
                                onClicked: integratedController.resetEllipseImage()
                            }

                            Button {
                                width: parent.width
                                text: "Run Find Ellipse"
                                onClicked: integratedController.runFindEllipseWithParams(findPolarityBox.currentIndex,
                                                                                         findMinResponse(),
                                                                                         findEllipseDirectionBox.currentIndex,
                                                                                         findCaliperCount(),
                                                                                         findProjectionWidth(),
                                                                                         findSearchLength(),
                                                                                         findEllipseLossBox.currentText)
                            }

                            Button {
                                width: parent.width
                                text: "Clear Tool Graphics"
                                onClicked: integratedController.clearToolGraphics()
                            }
                        }

                        Column {
                            width: parent.width
                            spacing: 10
                            visible: enableShapeMatchUi

                        Label {
                            width: parent.width
                            text: "Template Region"
                            color: "#f0f4f8"
                            font.pixelSize: 15
                            font.bold: true
                        }

                        Label { text: "Threshold"; color: "#cfd6de" }
                        ComboBox {
                            id: thresholdModeBox
                            width: parent.width
                            model: ["Fixed", "Otsu", "Adaptive"]
                        }

                        Row {
                            width: parent.width
                            spacing: 8
                            TextField {
                                id: thresholdLowField
                                width: (parent.width - parent.spacing) / 2
                                text: "80"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 255 }
                            }
                            TextField {
                                id: thresholdHighField
                                width: (parent.width - parent.spacing) / 2
                                text: "255"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 255 }
                            }
                        }

                        CheckBox {
                            id: invertThresholdCheck
                            text: "Invert"
                            checked: false
                        }

                        CheckBox {
                            id: largestRegionCheck
                            text: "Largest region"
                            checked: true
                        }

                        Label { text: "Morphology"; color: "#cfd6de" }
                        Row {
                            width: parent.width
                            spacing: 8
                            TextField {
                                id: morphOpenField
                                width: (parent.width - parent.spacing) / 2
                                text: "0"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 31 }
                            }
                            TextField {
                                id: morphCloseField
                                width: (parent.width - parent.spacing) / 2
                                text: "0"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 31 }
                            }
                        }

                        Label {
                            width: parent.width
                            text: "Subpixel Contour"
                            color: "#f0f4f8"
                            font.pixelSize: 15
                            font.bold: true
                        }

                        Label { text: "Canny"; color: "#cfd6de" }
                        Row {
                            width: parent.width
                            spacing: 8
                            TextField {
                                id: cannyLowField
                                width: (parent.width - parent.spacing) / 2
                                text: "50"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 255 }
                            }
                            TextField {
                                id: cannyHighField
                                width: (parent.width - parent.spacing) / 2
                                text: "150"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 0; top: 255 }
                            }
                        }

                        Label { text: "Gaussian sigma"; color: "#cfd6de" }
                        TextField {
                            id: gaussianSigmaField
                            width: parent.width
                            text: "1.0"
                            inputMethodHints: Qt.ImhFormattedNumbersOnly
                        }

                        Label { text: "Min contour length"; color: "#cfd6de" }
                        TextField {
                            id: minContourLengthField
                            width: parent.width
                            text: "8"
                            inputMethodHints: Qt.ImhDigitsOnly
                            validator: IntValidator { bottom: 1; top: 1000 }
                        }

                        Label { text: "Min edge points"; color: "#cfd6de" }
                        TextField {
                            id: minEdgePointCountField
                            width: parent.width
                            text: "20"
                            inputMethodHints: Qt.ImhDigitsOnly
                            validator: IntValidator { bottom: 0; top: 10000 }
                        }

                        Label { text: "Match angle range"; color: "#cfd6de" }
                        Row {
                            width: parent.width
                            spacing: 8
                            TextField {
                                id: angleStartField
                                width: (parent.width - parent.spacing) / 2
                                text: "0"
                                inputMethodHints: Qt.ImhFormattedNumbersOnly
                                validator: DoubleValidator { bottom: -3600; top: 3600; decimals: 3 }
                            }
                            TextField {
                                id: angleEndField
                                width: (parent.width - parent.spacing) / 2
                                text: "360"
                                inputMethodHints: Qt.ImhFormattedNumbersOnly
                                validator: DoubleValidator { bottom: -3600; top: 3600; decimals: 3 }
                            }
                        }

                        Button {
                            width: parent.width
                            text: "Extract Contour"
                            onClicked: integratedController.buildShapeTemplateFromCurrentModelRoiWithParams(shapeTemplateParams())
                        }

                        Label {
                            width: parent.width
                            text: "Gray Template Match"
                            color: "#f0f4f8"
                            font.pixelSize: 15
                            font.bold: true
                        }

                        Label { text: "Min score"; color: "#cfd6de" }
                        TextField {
                            id: grayMatchMinScoreField
                            width: parent.width
                            text: "0.70"
                            inputMethodHints: Qt.ImhFormattedNumbersOnly
                        }

                        Label { text: "Search step"; color: "#cfd6de" }
                        Row {
                            width: parent.width
                            spacing: 8
                            TextField {
                                id: grayMatchStepXField
                                width: (parent.width - parent.spacing) / 2
                                text: "1"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 1; top: 128 }
                            }
                            TextField {
                                id: grayMatchStepYField
                                width: (parent.width - parent.spacing) / 2
                                text: "1"
                                inputMethodHints: Qt.ImhDigitsOnly
                                validator: IntValidator { bottom: 1; top: 128 }
                            }
                        }

                        Label { text: "Top K"; color: "#cfd6de" }
                        TextField {
                            id: grayMatchTopKField
                            width: parent.width
                            text: "5"
                            inputMethodHints: Qt.ImhDigitsOnly
                            validator: IntValidator { bottom: 1; top: 128 }
                        }

                        CheckBox {
                            id: grayMatchSubpixelCheck
                            text: "Subpixel refine"
                            checked: true
                        }

                        Button {
                            width: parent.width
                            text: "Create Gray Template"
                            onClicked: integratedController.buildGrayTemplateFromCurrentModelRoi()
                        }

                        Button {
                            width: parent.width
                            text: "Run Gray Template Match"
                            onClicked: integratedController.runGrayTemplateMatch(grayMatchMinScore(),
                                                                                 grayMatchStepX(),
                                                                                 grayMatchStepY(),
                                                                                 grayMatchTopK(),
                                                                                 grayMatchSubpixelCheck.checked)
                        }
                        }
                    }
                }
            }

            Item {
                width: parent.width - 300
                height: parent.height

                VisionDisplay {
                    id: display
                    anchors.fill: parent
                    retainCpuImage: false
                    maxDebugOverlayPoints: 2000
                    debugLabelsEnabled: false
                }
            }
        }
    }

    Component.onCompleted: {
        integratedController.bindDisplay(display)
        integratedController.resetImage()
        display.resetModelRoi()
        display.modelRoiVisible = enableShapeMatchUi
        display.modelRoiEditable = enableShapeMatchUi
    }

    FileDialog {
        id: imageFileDialog
        title: "Load image"
        nameFilters: ["Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)", "All files (*)"]
        onAccepted: integratedController.loadImage(selectedFile)
    }

    FileDialog {
        id: groundTruthFileDialog
        title: "Load ground truth"
        nameFilters: ["Ground Truth (*.json)", "All files (*)"]
        onAccepted: {
            if (enableFindToolsUi)
                integratedController.loadFindGroundTruth(selectedFile)
            else
                integratedController.loadShapeGroundTruth(selectedFile)
        }
    }
}
