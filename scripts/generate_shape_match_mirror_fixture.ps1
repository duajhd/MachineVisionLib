param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\data\shape_match\fixtures"),
    [int]$Count = 16,
    [int]$Seed = 20260525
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
$glareBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(170, 255, 255, 245))
$shadowBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(185, 168, 170, 166))

# Intentionally non-axis-symmetric: asymmetric hook, notch, two unequal tabs, and off-center holes.
$localPolygon = @(
    @(-70.0, -38.0),
    @(34.0, -38.0),
    @(58.0, -23.0),
    @(38.0, -6.0),
    @(66.0, 12.0),
    @(23.0, 39.0),
    @(-55.0, 32.0),
    @(-42.0, 8.0),
    @(-76.0, -5.0)
)

function New-TransformedPoint {
    param(
        [double]$X,
        [double]$Y,
        [double]$ThetaRad,
        [double]$CenterX,
        [double]$CenterY,
        [bool]$Mirror
    )
    $lx = if ($Mirror) { -$X } else { $X }
    $ly = $Y
    $cosTheta = [Math]::Cos($ThetaRad)
    $sinTheta = [Math]::Sin($ThetaRad)
    return New-Object System.Drawing.PointF (($CenterX + $lx * $cosTheta - $ly * $sinTheta)),
                                            (($CenterY + $lx * $sinTheta + $ly * $cosTheta))
}

function Draw-Workpiece {
    param(
        [System.Drawing.Graphics]$Graphics,
        [double]$CenterX,
        [double]$CenterY,
        [double]$ThetaDeg,
        [bool]$Mirror
    )

    $thetaRad = $ThetaDeg * [Math]::PI / 180.0
    $points = New-Object 'System.Drawing.PointF[]' $localPolygon.Count
    for ($i = 0; $i -lt $localPolygon.Count; ++$i) {
        $points[$i] = New-TransformedPoint $localPolygon[$i][0] $localPolygon[$i][1] $thetaRad $CenterX $CenterY $Mirror
    }

    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddPolygon($points)
    $Graphics.FillPath($fillBrush, $path)
    $Graphics.DrawPath($outlinePen, $path)
    $path.Dispose()

    $holeA = New-TransformedPoint -36.0 -6.0 $thetaRad $CenterX $CenterY $Mirror
    $Graphics.FillEllipse($holeBrush, $holeA.X - 10.0, $holeA.Y - 10.0, 20.0, 20.0)
    $Graphics.DrawEllipse($holePen, $holeA.X - 10.0, $holeA.Y - 10.0, 20.0, 20.0)

    $holeB = New-TransformedPoint 24.0 18.0 $thetaRad $CenterX $CenterY $Mirror
    $Graphics.FillEllipse($holeBrush, $holeB.X - 6.0, $holeB.Y - 6.0, 12.0, 12.0)
    $Graphics.DrawEllipse($holePen, $holeB.X - 6.0, $holeB.Y - 6.0, 12.0, 12.0)

    $mark = New-TransformedPoint 42.0 -24.0 $thetaRad $CenterX $CenterY $Mirror
    $Graphics.FillEllipse($highlightBrush, $mark.X - 4.5, $mark.Y - 4.5, 9.0, 9.0)
}

function Draw-LocalPolygon {
    param(
        [System.Drawing.Graphics]$Graphics,
        [double]$CenterX,
        [double]$CenterY,
        [double]$ThetaDeg,
        [bool]$Mirror,
        [object[]]$LocalPoints,
        [System.Drawing.Brush]$Brush
    )

    $thetaRad = $ThetaDeg * [Math]::PI / 180.0
    $points = New-Object 'System.Drawing.PointF[]' $LocalPoints.Count
    for ($i = 0; $i -lt $LocalPoints.Count; ++$i) {
        $points[$i] = New-TransformedPoint $LocalPoints[$i][0] $LocalPoints[$i][1] $thetaRad $CenterX $CenterY $Mirror
    }
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddPolygon($points)
    $Graphics.FillPath($Brush, $path)
    $path.Dispose()
}

function Add-RandomNoise {
    param(
        [System.Drawing.Graphics]$Graphics,
        [object[]]$AllParts,
        [System.Random]$NoiseRng
    )

    for ($i = 0; $i -lt 210; ++$i) {
        $x1 = $NoiseRng.Next(20, $width - 20)
        $y1 = $NoiseRng.Next(20, $height - 20)
        $len = $NoiseRng.Next(10, 78)
        $angle = $NoiseRng.NextDouble() * [Math]::PI * 2.0
        $x2 = $x1 + [Math]::Cos($angle) * $len
        $y2 = $y1 + [Math]::Sin($angle) * $len
        $pen = if (($i % 3) -eq 0) { $scratchPen } else { $thinScratchPen }
        $Graphics.DrawLine($pen, [float]$x1, [float]$y1, [float]$x2, [float]$y2)
    }

    $glareLocal = @(
        @(-54.0, -24.0),
        @(30.0, -21.0),
        @(45.0, -9.0),
        @(-34.0, -7.0)
    )
    foreach ($idx in @(1, 4, 6, 9, 12, 14)) {
        if ($idx -lt $AllParts.Count) {
            Draw-LocalPolygon $Graphics $AllParts[$idx].x $AllParts[$idx].y $AllParts[$idx].theta_deg $AllParts[$idx].mirrored $glareLocal $glareBrush
        }
    }

    $occluderLocal = @(
        @(-44.0, -44.0),
        @(56.0, -34.0),
        @(49.0, -2.0),
        @(-50.0, -13.0)
    )
    foreach ($idx in @(2, 5, 10, 13)) {
        if ($idx -lt $AllParts.Count) {
            Draw-LocalPolygon $Graphics $AllParts[$idx].x $AllParts[$idx].y ($AllParts[$idx].theta_deg + 17.0) $AllParts[$idx].mirrored $occluderLocal $shadowBrush
        }
    }

    for ($i = 0; $i -lt 40; ++$i) {
        $inst = $AllParts[$NoiseRng.Next(0, $AllParts.Count)]
        $cx = [double]$inst.x + $NoiseRng.NextDouble() * 120.0 - 60.0
        $cy = [double]$inst.y + $NoiseRng.NextDouble() * 100.0 - 50.0
        $Graphics.DrawEllipse($scratchPen, [float]($cx - 7.0), [float]($cy - 7.0), 14.0, 14.0)
    }
}

$rng = [System.Random]::new($Seed)
$allParts = @()
$instances = @()
$distractors = @()
$index = 0
for ($row = 0; $row -lt 4 -and $index -lt $Count; ++$row) {
    for ($col = 0; $col -lt 5 -and $index -lt $Count; ++$col) {
        $baseX = 190.0 + $col * 300.0
        $baseY = 175.0 + $row * 245.0
        $centerX = [Math]::Round($baseX + $rng.NextDouble() * 42.0 - 21.0, 2)
        $centerY = [Math]::Round($baseY + $rng.NextDouble() * 42.0 - 21.0, 2)
        $thetaDeg = if ($index -eq 0) { 0.0 } else { [Math]::Round($rng.NextDouble() * 340.0 - 170.0, 2) }
        $mirrored = ($index -ge [Math]::Floor($Count / 2))

        Draw-Workpiece $graphics $centerX $centerY $thetaDeg $mirrored
        $item = [ordered]@{
            id = "part_$($index + 1)"
            x = $centerX
            y = $centerY
            theta_deg = $thetaDeg
            scale = 1.0
            mirrored = $mirrored
        }
        $allParts += $item
        if ($mirrored) {
            $distractors += $item
        } else {
            $instances += $item
        }
        ++$index
    }
}

$imageName = "workpieces_16_mirror.png"
$jsonName = "workpieces_16_mirror_gt.json"
$noisyImageName = "workpieces_16_mirror_noisy.png"
$noisyJsonName = "workpieces_16_mirror_noisy_gt.json"
$imagePath = Join-Path $OutDir $imageName
$jsonPath = Join-Path $OutDir $jsonName
$noisyImagePath = Join-Path $OutDir $noisyImageName
$noisyJsonPath = Join-Path $OutDir $noisyJsonName
$bitmap.Save($imagePath, [System.Drawing.Imaging.ImageFormat]::Png)

$trainingOriginX = [double]$allParts[0].x
$trainingOriginY = [double]$allParts[0].y
$trainingRoiX = [Math]::Round($trainingOriginX - 115.0, 2)
$trainingRoiY = [Math]::Round($trainingOriginY - 98.0, 2)
$trainingRoiWidth = 230.0
$trainingRoiHeight = 196.0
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
    distractors = $distractors
}

$groundTruth | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $jsonPath -Encoding UTF8

$templateRoi = [System.Drawing.Rectangle]::FromLTRB(
    [Math]::Max(0, [int][Math]::Floor($trainingRoiX)),
    [Math]::Max(0, [int][Math]::Floor($trainingRoiY)),
    [Math]::Min($width, [int][Math]::Ceiling($trainingRoiX + $trainingRoiWidth)),
    [Math]::Min($height, [int][Math]::Ceiling($trainingRoiY + $trainingRoiHeight)))
$cleanTemplatePatch = $bitmap.Clone($templateRoi, $bitmap.PixelFormat)
Add-RandomNoise $graphics $allParts ([System.Random]::new($Seed + 17))
$graphics.DrawImage($cleanTemplatePatch, $templateRoi, 0, 0, $templateRoi.Width, $templateRoi.Height, [System.Drawing.GraphicsUnit]::Pixel)
$bitmap.Save($noisyImagePath, [System.Drawing.Imaging.ImageFormat]::Png)
$groundTruth.image = $noisyImageName
$groundTruth | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $noisyJsonPath -Encoding UTF8

$outlinePen.Dispose()
$holePen.Dispose()
$scratchPen.Dispose()
$thinScratchPen.Dispose()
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
Write-Host "Positive instances: $($instances.Count), mirrored distractors: $($distractors.Count)"
