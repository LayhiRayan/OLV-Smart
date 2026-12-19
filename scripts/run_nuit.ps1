# Enchaine tous les calculs restants. Journal : D:\projet_olv\reports\nuit_log.txt
$ErrorActionPreference = "Continue"
Set-Location D:\projet_olv
$py  = "D:\projet_olv\venv\Scripts\python.exe"
$log = "D:\projet_olv\reports\nuit_log.txt"
$env:PIN_MEMORY = "False"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
function Run([string]$nom, [string[]]$arguments) {
    "=== $(Get-Date -Format s) DEBUT $nom ===" | Out-File $log -Append -Encoding utf8
    & $py @arguments 2>&1 | Out-File $log -Append -Encoding utf8
    "=== $(Get-Date -Format s) FIN $nom (code $LASTEXITCODE) ===" | Out-File $log -Append -Encoding utf8
}
Run "pip timm"            @("-m","pip","install","timm")
Run "convnext_tiny"       @("scripts\crops_models.py","convnext_tiny","--epochs","15","--patience","5")
Run "vit_tiny"            @("scripts\crops_models.py","vit_tiny","--epochs","15","--patience","5")
Run "resnet18 SGD"        @("scripts\crops_models.py","resnet18","--opt","sgd","--lr","0.01","--epochs","15","--patience","5")
Run "eval TEST yolo11s"   @("scripts\eval_real.py","runs\yolo11s_v1\weights\best.pt","test")
Run "demo images"         @("scripts\demo_images.py")
Run "yolo11m (long)"      @("scripts\compare_models.py","yolo11n","yolo11s","yolov8s","yolo11m")
"=== $(Get-Date -Format s) TOUT EST TERMINE ===" | Out-File $log -Append -Encoding utf8
