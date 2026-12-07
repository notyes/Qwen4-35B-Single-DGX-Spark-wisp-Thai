BEGIN { ansi = sprintf("%c", 27) "[[][0-9;]*m" }
{
  line = $0
  gsub(ansi, "", line)
  if (line ~ /\(RustFrontend pid=[0-9]+\)[[:space:]]+INFO[[:space:]]/ &&
      line ~ /\[access_log\.rs:[0-9]+\][[:space:]]+HTTP response[[:space:]]/ &&
      line ~ /[[:space:]]method=GET[[:space:]]+uri="\/health"[[:space:]]/ &&
      line ~ /[[:space:]]status=200([[:space:]]|$)/) next
  print
  fflush()
}
