"""ScoreH serve: OpenAI-style HTTP front end over the engine subprocess.

the reference engine P0 discipline:
- engine lives in a SUBPROCESS; the server only speaks the line protocol;
- crash -> lazy restart with a circuit breaker (3 deaths / 10 min -> fail fast);
- client disconnect -> STOP line to the engine (cancellation);
- empty result is an error, never a silent success.
"""