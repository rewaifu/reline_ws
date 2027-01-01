"""Protocol methods, one module per area: `run` (start/stop), `fs` (ls),
`configs` (preset files), `model_db` (models). Each handler answers the request it
was given and never touches the socket directly — `Connection` owns transport and
state. To refuse a request a handler raises: `Connection.dispatch` turns a
`RunError`, or whatever the filesystem said, into the `error` frame."""
