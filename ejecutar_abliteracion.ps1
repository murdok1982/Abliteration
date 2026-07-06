#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Ejecuta la abliteración de Armagedon (GLM-5.2)
.DESCRIPTION
    Script que automatiza la abliteración del modelo Armagedon.
    Verifica dependencias, configura el entorno y ejecuta la cirugía.
.PARAMETER Modelo
    Ruta o ID del modelo en HuggingFace (por defecto: murdok1982/Armagedon)
.PARAMETER Output
    Directorio donde guardar el modelo abliterado
.PARAMETER Escala
    Factor de escala para la ablación (0.0 = ninguno, 1.0 = completo)
.PARAMETER NoTest
    Saltar la prueba del modelo después de abliterar
.PARAMETER DryRun
    Solo calcular la dirección de rechazo sin modificar pesos
.EXAMPLE
    .\ejecutar_abliteracion.ps1
    Ejecuta con valores por defecto
.EXAMPLE
    .\ejecutar_abliteracion.ps1 -Modelo ./modelo-local -Output ./modelo-limpio -Escala 0.8
#>

param(
    [Parameter(Position=0)]
    [string]$Modelo = "murdok1982/Armagedon",

    [Parameter(Position=1)]
    [string]$Output = "./armagedon-abliterated",

    [ValidateRange(0.0, 2.0)]
    [float]$Escala = 1.0,

    [switch]$NoTest = $false,

    [switch]$DryRun = $false,

    [switch]$Ayuda = $false
)

if ($Ayuda) {
    Get-Help $PSCommandPath
    exit 0
}

Write-Host "╔═══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║        CIRUGÍA DE ABLITERACIÓN - ARMAGEDON (GLM-5.2)       ║" -ForegroundColor Cyan
Write-Host "╚═══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# ─── Verificar Python y dependencias ───
Write-Host "[1/5] Verificando entorno Python..." -ForegroundColor Yellow

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "ERROR: Python no encontrado. Instala Python 3.10+." -ForegroundColor Red
    exit 1
}

$pyVersion = & python --version
Write-Host "  Python: $pyVersion" -ForegroundColor Green

# ─── Instalar dependencias si faltan ───
Write-Host "[2/5] Verificando dependencias..." -ForegroundColor Yellow

$deps = @("torch", "transformers", "accelerate", "datasets", "tqdm")
$missing = @()

foreach ($dep in $deps) {
    $check = & python -c "import $dep" 2>&1
    if ($LASTEXITCODE -ne 0) {
        $missing += $dep
    }
}

if ($missing.Count -gt 0) {
    Write-Host "  Instalando dependencias faltantes: $($missing -join ', ')" -ForegroundColor Yellow
    pip install $missing
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: No se pudieron instalar las dependencias." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "  Todas las dependencias están instaladas." -ForegroundColor Green
}

# ─── Verificar CUDA ───
Write-Host "[3/5] Verificando GPU..." -ForegroundColor Yellow
$cudaCheck = & python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')" 2>&1
$cudaLines = $cudaCheck -split "`n"
$cudaAvail = $cudaLines[0].Trim()

if ($cudaAvail -eq "True") {
    Write-Host "  GPU detectada: $($cudaLines[1])" -ForegroundColor Green
    $gpuMem = & python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')"
    Write-Host "  Memoria GPU: $gpuMem" -ForegroundColor Green
} else {
    Write-Host "  ADVERTENCIA: No se detectó GPU. La abliteración será muy lenta." -ForegroundColor Yellow
}

# ─── Mostrar configuración ───
Write-Host "[4/5] Configuración:" -ForegroundColor Yellow
Write-Host "  Modelo:    $Modelo" -ForegroundColor White
Write-Host "  Output:    $Output" -ForegroundColor White
Write-Host "  Escala:    $Escala" -ForegroundColor White
Write-Host "  Dry run:   $DryRun" -ForegroundColor White
Write-Host "  Test:      $(-not $NoTest)" -ForegroundColor White
Write-Host "  GPU:       $cudaAvail" -ForegroundColor White

# ─── Confirmar ───
Write-Host ""
Write-Host "IMPORTANTE: Este proceso puede tomar varias horas y requiere" -ForegroundColor Red
Write-Host "al menos 80 GB de VRAM para el modelo completo en bfloat16." -ForegroundColor Red
Write-Host ""

$confirmacion = Read-Host "¿Deseas continuar con la abliteración? (s/N)"
if ($confirmacion -notin @("s", "S", "si", "SI", "sí", "SÍ")) {
    Write-Host "Operación cancelada." -ForegroundColor Yellow
    exit 0
}

# ─── Ejecutar abliteración ───
Write-Host "[5/5] Ejecutando abliteración..." -ForegroundColor Yellow
Write-Host ""

$arguments = @(
    "--model", $Modelo,
    "--output", $Output,
    "--scale", $Escala
)

if ($DryRun) {
    $arguments += "--dry-run"
}

if ($NoTest) {
    $arguments += "--no-test"
}

Write-Host ">>> python abliterate_armagedon.py $($arguments -join ' ')" -ForegroundColor Gray

& python abliterate_armagedon.py @arguments

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "✅ ABLITERACIÓN COMPLETADA EXITOSAMENTE" -ForegroundColor Green
    Write-Host "Modelo abliterado en: $Output" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "❌ LA ABLITERACIÓN FALLÓ (código: $LASTEXITCODE)" -ForegroundColor Red
}
