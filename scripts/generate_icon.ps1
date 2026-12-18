<#
.SYNOPSIS
    Genera el icono multi-resolucion (16, 32, 48, 64 y 256 px) en assets\app_icon.ico.
.DESCRIPTION
    Usa System.Drawing (.NET Framework integrado en Windows, sin dependencias externas)
    para dibujar un icono oscuro moderno (ondas de voz + lineas de transcripcion) y
    empaquetarlo como ICO multi-resolucion compatible con Tkinter, Windows y csc.exe:
      - 16, 32, 48, 64 px: DIB 32-bit BGRA con mascara AND (maxima compatibilidad Tk/Win32).
      - 256 px: PNG embebido (estandar Windows Vista/10/11).
#>
[CmdletBinding()]
param(
    [string]$OutputPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Drawing

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $OutputPath = Join-Path $ProjectRoot "assets\app_icon.ico"
} elseif (-not [System.IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = Join-Path $ProjectRoot $OutputPath
}

$OutDir = Split-Path -Parent $OutputPath
if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}

function New-RoundedRectPath {
    param(
        [float]$X,
        [float]$Y,
        [float]$Width,
        [float]$Height,
        [float]$Radius
    )
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $d = [Math]::Min($Radius * 2.0, [Math]::Min($Width, $Height))
    if ($d -le 0.5) {
        $path.AddRectangle((New-Object System.Drawing.RectangleF($X, $Y, $Width, $Height)))
        return $path
    }
    $path.AddArc($X, $Y, $d, $d, 180, 90)
    $path.AddArc($X + $Width - $d, $Y, $d, $d, 270, 90)
    $path.AddArc($X + $Width - $d, $Y + $Height - $d, $d, $d, 0, 90)
    $path.AddArc($X, $Y + $Height - $d, $d, $d, 90, 90)
    $path.CloseFigure()
    return $path
}

function Fill-RoundedRect {
    param(
        [System.Drawing.Graphics]$Graphics,
        [System.Drawing.Brush]$Brush,
        [float]$X,
        [float]$Y,
        [float]$Width,
        [float]$Height,
        [float]$Radius
    )
    $path = New-RoundedRectPath -X $X -Y $Y -Width $Width -Height $Height -Radius $Radius
    try {
        $Graphics.FillPath($Brush, $path)
    } finally {
        $path.Dispose()
    }
}

function Render-IconBitmap {
    param(
        [int]$Size
    )

    $bmp = New-Object System.Drawing.Bitmap($Size, $Size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    try {
        $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
        $g.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
        $g.Clear([System.Drawing.Color]::Transparent)

        $s = [float]$Size
        $pad = [Math]::Max(0.5, $s * 0.04)
        $boxSize = $s - ($pad * 2.0)
        $radius = $s * 0.22

        # Fondo redondeado oscuro con gradiente navy -> slate
        $bgRect = New-Object System.Drawing.RectangleF($pad, $pad, $boxSize, $boxSize)
        $bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
            $bgRect,
            [System.Drawing.Color]::FromArgb(255, 15, 23, 42),
            [System.Drawing.Color]::FromArgb(255, 30, 41, 59),
            45.0
        )
        try {
            Fill-RoundedRect -Graphics $g -Brush $bgBrush -X $pad -Y $pad -Width $boxSize -Height $boxSize -Radius $radius
        } finally {
            $bgBrush.Dispose()
        }

        # Borde sutil degradado cian -> verde esmeralda
        $borderWidth = [Math]::Max(1.0, $s * 0.045)
        $inset = $pad + ($borderWidth * 0.5)
        $innerBox = $s - ($inset * 2.0)
        $borderRect = New-Object System.Drawing.RectangleF($inset, $inset, $innerBox, $innerBox)
        $borderBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
            $borderRect,
            [System.Drawing.Color]::FromArgb(230, 56, 189, 248),
            [System.Drawing.Color]::FromArgb(230, 34, 197, 94),
            45.0
        )
        $borderPen = New-Object System.Drawing.Pen($borderBrush, $borderWidth)
        $borderPath = New-RoundedRectPath -X $inset -Y $inset -Width $innerBox -Height $innerBox -Radius ([Math]::Max(1.0, $radius - ($borderWidth * 0.4)))
        try {
            $g.DrawPath($borderPen, $borderPath)
        } finally {
            $borderPath.Dispose()
            $borderPen.Dispose()
            $borderBrush.Dispose()
        }

        # Mitad izquierda: 3 barras de onda de voz (audio -> texto)
        $barWidth = [Math]::Max(1.8, $s * 0.085)
        $barRadius = $barWidth * 0.5
        $barSpecs = @(
            @{ X = 0.21; H = 0.26; Color = [System.Drawing.Color]::FromArgb(255, 56, 189, 248) },
            @{ X = 0.33; H = 0.48; Color = [System.Drawing.Color]::FromArgb(255, 45, 212, 191) },
            @{ X = 0.45; H = 0.34; Color = [System.Drawing.Color]::FromArgb(255, 34, 197, 94) }
        )

        foreach ($spec in $barSpecs) {
            $bx = ($s * [float]$spec.X) - ($barWidth * 0.5)
            $bh = [Math]::Max(3.0, $s * [float]$spec.H)
            $by = ($s - $bh) * 0.5
            $bBrush = New-Object System.Drawing.SolidBrush($spec.Color)
            try {
                Fill-RoundedRect -Graphics $g -Brush $bBrush -X $bx -Y $by -Width $barWidth -Height $bh -Radius $barRadius
            } finally {
                $bBrush.Dispose()
            }
        }

        # Mitad derecha: lineas de texto/timestamps de NotebookLM
        $lineX = $s * 0.56
        $lineH = [Math]::Max(1.6, $s * 0.078)
        $lineRadius = $lineH * 0.5
        $lineSpecs = @(
            @{ Y = 0.31; W = 0.27; Color = [System.Drawing.Color]::FromArgb(255, 241, 245, 249) },
            @{ Y = 0.46; W = 0.22; Color = [System.Drawing.Color]::FromArgb(235, 203, 213, 225) },
            @{ Y = 0.61; W = 0.27; Color = [System.Drawing.Color]::FromArgb(255, 74, 222, 128) }
        )

        foreach ($ls in $lineSpecs) {
            $ly = ($s * [float]$ls.Y) - ($lineH * 0.5)
            $lw = [Math]::Max(3.0, $s * [float]$ls.W)
            $lBrush = New-Object System.Drawing.SolidBrush($ls.Color)
            try {
                Fill-RoundedRect -Graphics $g -Brush $lBrush -X $lineX -Y $ly -Width $lw -Height $lineH -Radius $lineRadius
            } finally {
                $lBrush.Dispose()
            }
        }

        # Punto de acento verde en esquina inferior derecha (solo en >= 32 px para nitidez)
        if ($Size -ge 32) {
            $dot = $s * 0.075
            $dx = $s * 0.77
            $dy = $s * 0.72
            $dotBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 56, 189, 248))
            try {
                $g.FillEllipse($dotBrush, $dx, $dy, $dot, $dot)
            } finally {
                $dotBrush.Dispose()
            }
        }

        return $bmp
    } catch {
        $bmp.Dispose()
        throw
    } finally {
        $g.Dispose()
    }
}

function Convert-BitmapToDibFrame {
    param(
        [System.Drawing.Bitmap]$Bitmap
    )
    $w = $Bitmap.Width
    $h = $Bitmap.Height
    $andRowStride = [int](([Math]::Floor(($w + 31) / 32)) * 4)
    $xorSize = $w * $h * 4
    $andSize = $andRowStride * $h

    $ms = New-Object System.IO.MemoryStream
    $bw = New-Object System.IO.BinaryWriter($ms)
    try {
        # BITMAPINFOHEADER (40 bytes)
        $bw.Write([UInt32]40)                 # biSize
        $bw.Write([Int32]$w)                  # biWidth
        $bw.Write([Int32]($h * 2))            # biHeight (XOR + AND)
        $bw.Write([UInt16]1)                  # biPlanes
        $bw.Write([UInt16]32)                 # biBitCount (32-bit BGRA)
        $bw.Write([UInt32]0)                  # biCompression (BI_RGB)
        $bw.Write([UInt32]($xorSize + $andSize)) # biSizeImage
        $bw.Write([Int32]0)                   # biXPelsPerMeter
        $bw.Write([Int32]0)                   # biYPelsPerMeter
        $bw.Write([UInt32]0)                  # biClrUsed
        $bw.Write([UInt32]0)                  # biClrImportant

        # Pixeles BGRA en orden bottom-up
        $xorBytes = New-Object byte[] $xorSize
        $andBytes = New-Object byte[] $andSize
        for ($y = 0; $y -lt $h; $y++) {
            $srcY = ($h - 1) - $y
            $xorRowOffset = $y * $w * 4
            $andRowOffset = $y * $andRowStride
            for ($x = 0; $x -lt $w; $x++) {
                $px = $Bitmap.GetPixel($x, $srcY)
                $idx = $xorRowOffset + ($x * 4)
                $xorBytes[$idx] = $px.B
                $xorBytes[$idx + 1] = $px.G
                $xorBytes[$idx + 2] = $px.R
                $xorBytes[$idx + 3] = $px.A
                if ($px.A -lt 16) {
                    $byteIdx = $andRowOffset + [int]([Math]::Floor($x / 8))
                    $bitMask = [byte](1 -shl (7 - ($x % 8)))
                    $andBytes[$byteIdx] = [byte]($andBytes[$byteIdx] -bor $bitMask)
                }
            }
        }
        $bw.Write($xorBytes)
        $bw.Write($andBytes)
        $bw.Flush()
        return $ms.ToArray()
    } finally {
        $bw.Dispose()
        $ms.Dispose()
    }
}

function Convert-BitmapToPngFrame {
    param(
        [System.Drawing.Bitmap]$Bitmap
    )
    $ms = New-Object System.IO.MemoryStream
    try {
        $Bitmap.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
        return $ms.ToArray()
    } finally {
        $ms.Dispose()
    }
}

$Sizes = @(16, 32, 48, 64, 256)
$Frames = New-Object System.Collections.Generic.List[hashtable]

foreach ($sz in $Sizes) {
    $bmp = Render-IconBitmap -Size $sz
    try {
        if ($sz -ge 256) {
            $data = Convert-BitmapToPngFrame -Bitmap $bmp
        } else {
            $data = Convert-BitmapToDibFrame -Bitmap $bmp
        }
        $Frames.Add(@{
            Size = $sz
            Data = $data
        })
    } finally {
        $bmp.Dispose()
    }
}

$TempPath = "$OutputPath.tmp"
$fs = New-Object System.IO.FileStream($TempPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
$writer = New-Object System.IO.BinaryWriter($fs)
try {
    # ICONDIR header (6 bytes)
    $writer.Write([UInt16]0)             # idReserved
    $writer.Write([UInt16]1)             # idType (1 = ICO)
    $writer.Write([UInt16]$Frames.Count) # idCount

    $offset = [UInt32](6 + (16 * $Frames.Count))
    foreach ($frame in $Frames) {
        $sz = [int]$frame.Size
        $dimByte = if ($sz -ge 256) { [byte]0 } else { [byte]$sz }
        $bytes = [byte[]]$frame.Data

        # ICONDIRENTRY (16 bytes)
        $writer.Write($dimByte)              # bWidth
        $writer.Write($dimByte)              # bHeight
        $writer.Write([byte]0)               # bColorCount
        $writer.Write([byte]0)               # bReserved
        $writer.Write([UInt16]1)             # wPlanes
        $writer.Write([UInt16]32)            # wBitCount
        $writer.Write([UInt32]$bytes.Length) # dwBytesInRes
        $writer.Write($offset)               # dwImageOffset

        $offset = [UInt32]($offset + $bytes.Length)
    }

    foreach ($frame in $Frames) {
        $writer.Write([byte[]]$frame.Data)
    }
    $writer.Flush()
} finally {
    $writer.Dispose()
    $fs.Dispose()
}

Move-Item -LiteralPath $TempPath -Destination $OutputPath -Force
$fileLen = (Get-Item -LiteralPath $OutputPath).Length
Write-Output "[ICON] Generado: $OutputPath ($fileLen bytes | resoluciones: $($Sizes -join ', ') px)"
