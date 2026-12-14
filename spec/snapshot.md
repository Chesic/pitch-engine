# PitchSnapshot format, v0.1

The engine's only input. Like FEN for chess engines, it describes one moment fully enough to analyze, without knowing who the teams are.

```jsonc
{
  "t": 1234.56,                       // seconds since the start of the match or stream
  "pitch": { "length": 105, "width": 68 },
  "attack": { "A": 1, "B": -1 },      // +1 = attacks towards x = length
  "ball": { "x": 73.0, "y": 34.0, "z": 0.2, "owner": "a8" },  // owner optional
  "players": [
    { "id": "a8", "team": "A", "x": 72.1, "y": 33.8, "vx": 3.2, "vy": -0.4,
      "visible": true, "confidence": 0.97, "isGoalkeeper": false }
  ],
  "source": "metrica-sample-1"
}
```

## Rules
- **Units:** meters and m/s. The origin is a pitch corner, x runs along the length and y across the width.
- **Teams** are just `A` and `B`. Input adapters assign them, for example by jersey-color clustering. No names are needed.
- **`visible: false`** means the position is estimated, for example a player off-screen in a broadcast.
- **`confidence`** in [0, 1] says how sure the adapter is. The engine reduces an uncertain player's influence and reports overall confidence for the momentum band.
- **Fewer than 22 players is allowed.** Missing players are simply ignored. Adapters should estimate them where they can.
- **`ball.confidence`** (optional, 0–1): how sure the adapter is about the ball position. The video tracker sets it.
- **Velocities** may be 0 if unknown. Adapters should smooth positions over about 0.2–0.5 s to get velocities.
- **`attack`** must be set per half. Adapters can infer it from the goalkeepers' average x positions.
