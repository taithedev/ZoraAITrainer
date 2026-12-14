$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object Windows.Forms.Form
$form.Text = 'Zora AI Trainer - Start training'
$form.StartPosition = 'CenterScreen'
$form.ClientSize = New-Object Drawing.Size(736,386)
$form.AutoScaleMode = 'Dpi'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.MinimizeBox = $false
$form.BackColor = [Drawing.Color]::FromArgb(18,19,29)
$form.ForeColor = [Drawing.Color]::FromArgb(246,243,255)
$form.Font = New-Object Drawing.Font('Segoe UI',10)
function Add-Label($text,$x,$y,$w,$h) {
 $l=New-Object Windows.Forms.Label
 $l.Text=$text; $l.Location=New-Object Drawing.Point($x,$y)
 $l.Size=New-Object Drawing.Size($w,$h); $form.Controls.Add($l)
 return $l
}
function Add-Button($text,$x,$y,$w) {
 $b=New-Object Windows.Forms.Button
 $b.Text=$text; $b.Location=New-Object Drawing.Point($x,$y)
 $b.Size=New-Object Drawing.Size($w,36); $b.FlatStyle='Flat'
 $b.BackColor=[Drawing.Color]::FromArgb(41,42,62); $b.ForeColor=$form.ForeColor
 $form.Controls.Add($b); return $b
}
function Add-Box($x,$y,$w,$accessible) {
 $t=New-Object Windows.Forms.TextBox
 $t.AccessibleName=$accessible; $t.Location=New-Object Drawing.Point($x,$y)
 $t.Size=New-Object Drawing.Size($w,30); $t.Font=New-Object Drawing.Font('Segoe UI',11)
 $t.BackColor=[Drawing.Color]::FromArgb(30,31,46); $t.ForeColor=$form.ForeColor
 $form.Controls.Add($t); return $t
}
$headline=Add-Label 'Start training' 25 21 675 47
$headline.Font=New-Object Drawing.Font('Segoe UI',24,[Drawing.FontStyle]::Bold)
$hint=Add-Label 'Choose two things. Zora picks the training settings for you.' 27 74 670 26
$hint.ForeColor=[Drawing.Color]::FromArgb(206,197,230)
$null=Add-Label '1. Model folder' 27 120 680 24
$model=Add-Box 28 152 526 'Model folder, where Zora will save'
$chooseModel=Add-Button 'Choose folder' 565 147 143
$null=Add-Label '2. Dataset' 27 200 680 24
$dataset=Add-Box 28 232 411 'Dataset file or folder'
$file=Add-Button 'Choose file' 449 227 114
$folder=Add-Button 'Choose folder' 571 227 137
$status=Add-Label 'You can paste paths here or use the buttons.' 27 274 675 31
$status.ForeColor=[Drawing.Color]::FromArgb(206,197,230)
$cancel=Add-Button 'Cancel' 475 327 100
$start=Add-Button 'Start training' 585 327 123
$start.BackColor=[Drawing.Color]::FromArgb(184,160,255)
$start.ForeColor=[Drawing.Color]::FromArgb(23,15,46)
$start.Enabled=$false
$cancel.DialogResult=[Windows.Forms.DialogResult]::Cancel
$form.AcceptButton=$start; $form.CancelButton=$cancel
function Update-Ready {
 $m=$model.Text.Trim().Trim('"')
 $saved=$false
 if ($m) { try { $saved=[IO.File]::Exists([IO.Path]::Combine($m,'project.json')) } catch {} }
 $start.Enabled=([bool]$m -and ($saved -or [bool]$dataset.Text.Trim()))
 if ($saved) {
  $start.Text='Resume training'
  $status.Text='Leave Dataset blank to keep using the saved copy.'
 } else {
  $start.Text='Start training'
  $status.Text='Use a dataset file or a folder that contains your training text.'
 }
}
$model.Add_TextChanged({Update-Ready})
$dataset.Add_TextChanged({Update-Ready})
function Pick-Folder($box,$newFolder,$label) {
 $d=New-Object Windows.Forms.FolderBrowserDialog
 try {
  $d.Description=$label; $d.ShowNewFolderButton=$newFolder
  if ([IO.Directory]::Exists($box.Text)) { $d.SelectedPath=$box.Text }
  if ($d.ShowDialog($form) -eq [Windows.Forms.DialogResult]::OK) { $box.Text=$d.SelectedPath }
 } finally { $d.Dispose() }
}
$chooseModel.Add_Click({Pick-Folder $model $true 'Choose or create a model folder'})
$folder.Add_Click({Pick-Folder $dataset $false 'Choose a dataset folder'})
$file.Add_Click({
 $d=New-Object Windows.Forms.OpenFileDialog
 try {
  $d.Title='Choose a dataset'
  $d.Filter='Dataset files (*.txt;*.jsonl;*.csv;*.json;*.md)|*.txt;*.jsonl;*.csv;*.json;*.md|All files (*.*)|*.*'
  if ($d.ShowDialog($form) -eq [Windows.Forms.DialogResult]::OK) { $dataset.Text=$d.FileName }
 } finally { $d.Dispose() }
})
$start.Add_Click({$form.DialogResult=[Windows.Forms.DialogResult]::OK; $form.Close()})
try {
 if ($form.ShowDialog() -eq [Windows.Forms.DialogResult]::OK) {
  [Console]::WriteLine((@{folder=$model.Text;source=$dataset.Text}|ConvertTo-Json -Compress))
 } else { [Console]::WriteLine('{"cancel":true}') }
} finally { $form.Dispose() }
