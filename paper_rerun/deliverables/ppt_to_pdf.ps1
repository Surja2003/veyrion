param([string]$in, [string]$out)
$app = New-Object -ComObject PowerPoint.Application
try {
  $pres = $app.Presentations.Open($in, $true, $false, $false)
  $pres.SaveAs($out, 32)
  "slides=" + $pres.Slides.Count
  $pres.Close()
} finally { $app.Quit() }
