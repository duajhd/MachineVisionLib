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
            minEdgePointCount: Number(minEdgePointCountField.text)
        }
    }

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
                    onClicked: groundTruthFileDialog.open()
                }

                Button {
                    text: "Reset Image"
                    onClicked: integratedController.resetImage()
                }

                Button {
                    text: "Edit Template ROI"
                    onClicked: integratedController.showEditableShapeTemplateRoi()
                }

                Button {
                    text: "Build Shape Template"
                    onClicked: integratedController.buildShapeTemplateFromCurrentModelRoiWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Build Model V2"
                    onClicked: integratedController.buildShapeTemplateV2FromCurrentModelRoiWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Run Coarse Match"
                    onClicked: integratedController.runCoarseShapeMatchWithParams(shapeTemplateParams())
                }

                Button {
                    text: "Run Coarse Match V2"
                    onClicked: integratedController.runCoarseShapeMatchV2WithParams(shapeTemplateParams())
                }

                Button {
                    text: "Clear"
                    onClicked: integratedController.clearShapeMatchGraphics()
                }

                Label {
                    width: parent.width - 1030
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

                        Button {
                            width: parent.width
                            text: "Extract Contour"
                            onClicked: integratedController.buildShapeTemplateFromCurrentModelRoiWithParams(shapeTemplateParams())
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
                }
            }
        }
    }

    Component.onCompleted: {
        integratedController.bindDisplay(display)
        integratedController.resetImage()
        display.resetModelRoi()
        display.modelRoiVisible = true
        display.modelRoiEditable = true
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
        onAccepted: integratedController.loadShapeGroundTruth(selectedFile)
    }
}
