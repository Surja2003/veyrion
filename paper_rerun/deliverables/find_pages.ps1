param([string]$in, [string]$queries, [string]$out, [string]$pdf)
# For each line in $queries, print "<query>`t<page>" (page as displayed, honouring numbering restarts).
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
  $d = $w.Documents.Open($in, $false, $true)
  $d.Repaginate()
  $lines = Get-Content -Encoding UTF8 $queries
  $res = @()
  foreach ($q in $lines) {
    if ($q.Trim() -eq '') { continue }
    $r = $d.Content
    $f = $r.Find
    $f.ClearFormatting()
    $f.MatchCase = $true
    $f.Forward = $true
    $f.Wrap = 0
    $page = ''
    # skip hits inside the list/TOC tables: take the last occurrence
    while ($f.Execute($q)) {
      $page = $r.Information(1)
      $r.Collapse(0)
    }
    $res += "$q`t$page"
  }
  $res | Out-File -Encoding utf8 $out
  "pages=" + $d.ComputeStatistics(2)
  if ($pdf) { $d.ExportAsFixedFormat($pdf, 17) }
  $d.Close($false)
} finally { $w.Quit() }
