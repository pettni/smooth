# Keep fenced code verbatim. Convert GitHub math delimiters for Doxygen.
/^```/,/^```/b
/^\$\$$/ {
  s/.*/\\f[/
  :display
  n
  /^\$\$$/!b display
  s/.*/\\f]/
  b
}
s/\$\([^$]*\)\$/\\f$\1\\f$/g
