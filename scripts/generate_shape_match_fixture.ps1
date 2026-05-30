param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\data\shape_match\fixtures"),
    [int]$Count = 16,
    [int]$Seed = 20260524
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Drawing

if ($Count -lt 10 -or $Count -gt 20) {
    throw "Count must be in the range [10, 20]."
}

[System.IO.Directory]::CreateDirectory($OutDir) | Out-Null

$width = 1600
$height = 1100
$background = [System.Drawing.Color]::FromArgb(238, 238, 232)
$partFill = [System.Drawing.Color]::FromArgb(82, 88, 96)
$outlineColor = [System.Drawing.Color]::FromArgb(18, 22, 26)
$highlightColor = [System.Drawing.Color]::FromArgb(126, 136, 146)

$bitmap = New-Object System.Drawing.Bitmap $width, $height, ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$graphics.Clear($background)

$fillBrush = New-Object System.Drawing.SolidBrush $partFill
$holeBrush = New-Object System.Drawing.SolidBrush $background
$highlightBrush = New-Object System.Drawing.SolidBrush $highlightColor
$outlinePen = New-Object System.Drawing.Pen $outlineColor, 4.0
$holePen = New-Object System.Drawing.Pen $outlineColor, 2.4
$scratchPen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(125, 45, 49, 54)), 2.0
$thinScratchPen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(95, 120, 125, 130)), 1.2
$bridgePen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(88, 94, 102)), 14.0
$bridgeEdgePen = New-Object System.Drawing.Pen $outlineColor, 3.0
$glareBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(170, 255, 255, 245))
$shadowBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(185, 168, 170, 166))

$localPolygon = @(
    @(-62.0, -34.0),
    @(42.0, -34.0),
    @(42.0, -12.0),
    @(18.0, -12.0),
    @(18.0, 34.0),
    @(-62.0, 34.0)
)

function New-RotatedPoint {
    param(
        [double]$X,
        [double]$Y,
        [double]$ThetaRad,
        [double]$CenterX,
        [double]$CenterY
    )
    $cosTheta = [Math]::Cos($ThetaRad)
    $sinTheta = [Math]::Sin($ThetaRad)
    return New-Object System.Drawing.PointF (($CenterX + $X * $cosTheta - $Y * $sinTheta)),
                                            (($CenterY + $X * $sinTheta + $Y * $cosTheta))
}

function Draw-Workpiece {
    param(
        [System.Drawing.Graphics]$Graphics,
        [double]$CenterX,
        [double]$CenterY,
        [double]$ThetaDeg
    )

    $thetaRad = $ThetaDeg * [Math]::PI / 180.0
    $points = New-Object 'System.Drawing.PointF[]' $localPolygon.Count
    for ($i = 0; $i -lt $localPolygon.Count; ++$i) {
        $points[$i] = New-RotatedPoint $localPolygon[$i][0] $localPolygon[$i][1] $thetaRad $CenterX $CenterY
    }

    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddPolygon($points)
    $Graphics.FillPath($fillBrush, $path)
    $Graphics.DrawPath($outlinePen, $path)
    $path.Dispose()

    $holeCenter = New-RotatedPoint -30.0 0.0 $thetaRad $CenterX $CenterY
    $Graphics.FillEllipse($holeBrush, $holeCenter.X - 11.0, $holeCenter.Y - 11.0, 22.0, 22.0)
    $Graphics.DrawEllipse($holePen, $holeCenter.X - 11.0, $holeCenter.Y - 11.0, 22.0, 22.0)

    $markCenter = New-RotatedPoint 30.0 -23.0 $thetaRad $CenterX $CenterY
    $Graphics.FillEllipse($highlightBrush, $markCenter.X - 5.0, $markCenter.Y - 5.0, 10.0, 10.0)
}

function Draw-LocalPolygon {
    param(
        [System.Drawing.Graphics]$Graphics,
        [double]$CenterX,
        [double]$CenterY,
        [double]$ThetaDeg,
        [object[]]$LocalPoints,
        [System.Drawing.Brush]$Brush
    )

    $thetaRad = $ThetaDeg * [Math]::PI / 180.0
    $points = New-Object 'System.Drawing.PointF[]' $LocalPoints.Count
    for ($i = 0; $i -lt $LocalPoints.Count; ++$i) {
        $points[$i] = New-RotatedPoint $LocalPoints[$i][0] $LocalPoints[$i][1] $thetaRad $CenterX $CenterY
    }
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddPolygon($points)
    $Graphics.FillPath($Brush, $path)
    $path.Dispose()
}

function Add-RobustnessNoise {
    param(
        [System.Drawing.Graphics]$Graphics,
        [object[]]$Instances,
        [System.Random]$NoiseRng
    )

    for ($i = 0; $i -lt 170; ++$i) {
        $x1 = $NoiseRng.Next(20, $width - 20)
        $y1 = $NoiseRng.Next(20, $height - 20)
        $len = $NoiseRng.Next(12, 72)
        $angle = $NoiseRng.NextDouble() * [Math]::PI * 2.0
        $x2 = $x1 + [Math]::Cos($angle) * $len
        $y2 = $y1 + [Math]::Sin($angle) * $len
        $pen = if (($i % 3) -eq 0) { $scratchPen } else { $thinScratchPen }
        $Graphics.DrawLine($pen, [float]$x1, [float]$y1, [float]$x2, [float]$y2)
    }

    $glareLocal = @(
        @(-48.0, -23.0),
        @(24.0, -23.0),
        @(33.0, -13.0),
        @(-38.0, -10.0)
    )
    foreach ($idx in @(1, 3, 6, 8, 12, 14)) {
        if ($idx -lt $Instances.Count) {
            Draw-LocalPolygon $Graphics $Instances[$idx].x $Instances[$idx].y $Instances[$idx].theta_deg $glareLocal $glareBrush
        }
    }

    $occluderLocal = @(
        @(-36.0, -47.0),
        @(54.0, -39.0),
        @(49.0, -6.0),
        @(-44.0, -13.0)
    )
    foreach ($idx in @(2, 5, 9, 13)) {
        if ($idx -lt $Instances.Count) {
            Draw-LocalPolygon $Graphics $Instances[$idx].x $Instances[$idx].y ($Instances[$idx].theta_deg + 18.0) $occluderLocal $shadowBrush
        }
    }

    foreach ($pair in @(@(1, 2), @(6, 7), @(10, 11), @(13, 14))) {
        if ($pair[0] -lt $Instances.Count -and $pair[1] -lt $Instances.Count) {
            $a = $Instances[$pair[0]]
            $b = $Instances[$pair[1]]
            $Graphics.DrawLine($bridgeEdgePen, [float]$a.x, [float]$a.y, [float]$b.x, [float]$b.y)
            $Graphics.DrawLine($bridgePen, [float]$a.x, [float]$a.y, [float]$b.x, [float]$b.y)
        }
    }

    for ($i = 0; $i -lt 34; ++$i) {
        $inst = $Instances[$NoiseRng.Next(0, $Instances.Count)]
        $cx = [double]$inst.x + $NoiseRng.NextDouble() * 112.0 - 56.0
        $cy = [double]$inst.y + $NoiseRng.NextDouble() * 94.0 - 47.0
        $Graphics.DrawEllipse($scratchPen, [float]($cx - 7.0), [float]($cy - 7.0), 14.0, 14.0)
    }
}

$rng = [System.Random]::new($Seed)
$instances = @()
$index = 0
for ($row = 0; $row -lt 4 -and $index -lt $Count; ++$row) {
    for ($col = 0; $col -lt 5 -and $index -lt $Count; ++$col) {
        $baseX = 190.0 + $col * 300.0
        $baseY = 175.0 + $row * 245.0
        $centerX = [Math]::Round($baseX + $rng.NextDouble() * 42.0 - 21.0, 2)
        $centerY = [Math]::Round($baseY + $rng.NextDouble() * 42.0 - 21.0, 2)
        $thetaDeg = if ($index -eq 0) { 0.0 } else { [Math]::Round($rng.NextDouble() * 340.0 - 170.0, 2) }

        Draw-Workpiece $graphics $centerX $centerY $thetaDeg
        $instances += [ordered]@{
            id = "part_$($index + 1)"
            x = $centerX
            y = $centerY
            theta_deg = $thetaDeg
            scale = 1.0
        }
        ++$index
    }
}

$imageName = "workpieces_16.png"
$jsonName = "workpieces_16_gt.json"
$noisyImageName = "workpieces_16_noisy.png"
$noisyJsonName = "workpieces_16_noisy_gt.json"
$imagePath = Join-Path $OutDir $imageName
$jsonPath = Join-Path $OutDir $jsonName
$noisyImagePath = Join-Path $OutDir $noisyImageName
$noisyJsonPath = Join-Path $OutDir $noisyJsonName
$bitmap.Save($imagePath, [System.Drawing.Imaging.ImageFormat]::Png)

$trainingOriginX = [double]$instances[0].x
$trainingOriginY = [double]$instances[0].y
$trainingRoiX = [Math]::Round($trainingOriginX - 105.0, 2)
$trainingRoiY = [Math]::Round($trainingOriginY - 92.0, 2)
$trainingRoiWidth = 210.0
$trainingRoiHeight = 184.0
$groundTruth = [ordered]@{
    image = $imageName
    training = [ordered]@{
        roi = [ordered]@{
            x = $trainingRoiX
            y = $trainingRoiY
            width = $trainingRoiWidth
            height = $trainingRoiHeight
        }
        origin = [ordered]@{
            x = $trainingOriginX
            y = $trainingOriginY
            kind = "template_origin"
        }
    }
    pose_convention = [ordered]@{
        origin = "template_origin"
        angle_unit = "deg"
        positive_theta = "image_y_down"
    }
    instances = $instances
}

$groundTruth | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $jsonPath -Encoding UTF8

$templateRoi = [System.Drawing.Rectangle]::FromLTRB(
    [Math]::Max(0, [int][Math]::Floor($trainingRoiX)),
    [Math]::Max(0, [int][Math]::Floor($trainingRoiY)),
    [Math]::Min($width, [int][Math]::Ceiling($trainingRoiX + $trainingRoiWidth)),
    [Math]::Min($height, [int][Math]::Ceiling($trainingRoiY + $trainingRoiHeight)))
$cleanTemplatePatch = $bitmap.Clone($templateRoi, $bitmap.PixelFormat)
Add-RobustnessNoise $graphics $instances ([System.Random]::new($Seed + 17))
$graphics.DrawImage($cleanTemplatePatch, $templateRoi, 0, 0, $templateRoi.Width, $templateRoi.Height, [System.Drawing.GraphicsUnit]::Pixel)
$bitmap.Save($noisyImagePath, [System.Drawing.Imaging.ImageFormat]::Png)
$groundTruth.image = $noisyImageName
$groundTruth | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $noisyJsonPath -Encoding UTF8

$outlinePen.Dispose()
$holePen.Dispose()
$scratchPen.Dispose()
$thinScratchPen.Dispose()
$bridgePen.Dispose()
$bridgeEdgePen.Dispose()
$fillBrush.Dispose()
$holeBrush.Dispose()
$highlightBrush.Dispose()
$glareBrush.Dispose()
$shadowBrush.Dispose()
$cleanTemplatePatch.Dispose()
$graphics.Dispose()
$bitmap.Dispose()

Write-Host "Generated $imagePath"
Write-Host "Generated $jsonPath"
Write-Host "Generated $noisyImagePath"
Write-Host "Generated $noisyJsonPath"
