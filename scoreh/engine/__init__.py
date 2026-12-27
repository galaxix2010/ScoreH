"""ScoreH engine: process-isolated inference engine (the reference engine P0 discipline).

The engine is a subprocess: the server (or CLI) talks to it over a line
protocol on stdin/stdout. Crash isolation, cancellation and the empty-result
error rule all live at this boundary.
"""