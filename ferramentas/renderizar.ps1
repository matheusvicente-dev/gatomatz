# Desenha no Blender os quadros do gato que ainda faltam (estudio-3d/renders).
# Os quadros prontos são pulados, então pode parar e rodar de novo quando quiser: continua de onde estava.
$raiz = Split-Path $PSScriptRoot
$blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
$partes = 3  # 3 deram o melhor ritmo; com 4, os 16 GB de memória deste computador acabam
$procs = foreach ($k in 0..($partes - 1)) {
    $env:CAT_PART = "$k/$partes"
    Start-Process $blender -ArgumentList "-b --factory-startup -P estudio-3d/cat3d.py -- anims estudio-3d/renders 272 64" `
        -WorkingDirectory $raiz -NoNewWindow -PassThru `
        -RedirectStandardOutput "$env:TEMP\gatomatz_render_$k.log" -RedirectStandardError "$env:TEMP\gatomatz_render_$k.err"
}
$procs | Wait-Process
