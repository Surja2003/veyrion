param([string]$in, [string]$out)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
  $d = $w.Documents.Open($in, $false, $true)
  $d.Repaginate()
  $pages = $d.ComputeStatistics(2)
  $d.ExportAsFixedFormat($out, 17)
  $d.Close($false)
  "pages=$pages"
} finally { $w.Quit() }
