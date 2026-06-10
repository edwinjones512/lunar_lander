# Lunar Lander Clone with AI + Training

**Quick Start (in order):**
- Play with WASD; try for a successful landing (or long attempt) to demonstrate sustained thrust.
- Click "Start Recording Human" before your session; "Stop Recording" after.
- Click "Imitate Human Demos" to pre-train the AI from your play (behavioral cloning).
- Click "Train 250 episodes" or "Train +300 more" for RL fine-tuning (use multiple times).
- Click "Evaluate (test landings)" to check AI success rate over 50 episodes.
- Click "AI Control" (or SPACE) to watch the AI; "Reset AI" to start over.

**Project**

Phaser.js + custom physics (gravity, main thrust, independent left/right rotation thrusters for orientation, fuel). 

Human controls: WASD. 

AI: TensorFlow.js Actor-Critic RL (policy gradient + value baseline + entropy regularization) with curriculum learning (easy-to-hard starts) and a duration head for sustained/long thrusts (1-12 frames; essential because only long holds provide enough braking to reduce vy for hover/landing; short pulses fail per the reward and physics). 

Dense rewards reward upright, consecutive/sustained thrust when falling, slowing the fall (vy decrease), and hover (low |vy| near pad). 

Human imitation learning via recording your (state, action, hold) demos during WASD play and behavioral cloning (supervised pre-train on policy + duration heads) to bootstrap before/after RL. 

Evaluate reports real % successful landings. The AI learns to use left/right thrusters separately via state (sin/cos angle, vAngle) and recovery rewards/safety.

## Running the Game

```bash
npm install
npm run dev
```

- Game opens automatically at http://localhost:5173
- Play with WASD + R to restart
- Press SPACE in the game (or use the sidebar buttons) to hand control to the AI

### Training speed notes
Training data collection (the expensive part) runs many headless `LanderPhysics` episodes + frequent tiny `model.predict` + sampling calls.

Recent changes for speed:
- Force the `cpu` TensorFlow.js backend (WebGL has high overhead for batch-1 inference + repeated `dataSync` on a tiny net).
- Use `tf.multinomial` so we only ever synchronize a single integer per decision instead of full probability vectors.
- Much rarer `await setTimeout(0)` yields inside training episodes (the dominant source of wall-clock overhead while keeping the UI somewhat responsive).

Expect 250 episodes to take roughly 60-150s depending on browser/machine (was ~500s before the above changes). The "Train" buttons deliberately keep the visible Phaser scene running (set to human mode) so you can watch the lander while training happens. For maximum speed you can minimize other browser tabs/activity.

## Controls

| Key   | Action          |
|-------|-----------------|
| W     | Fire main engine (thrust) |
| A     | Rotate counter-clockwise |
| D     | Rotate clockwise |
| R     | Restart run |
| SPACE | Toggle AI / Human control |

## Tests

```bash
npm test
# or
npm run test:watch
```

Current tests cover:
- Gravity and no-thrust behavior
- Thrust changes velocity correctly relative to angle
- Rotation via A/D
- Helper functions for input mapping
- **Successful landing** under proper conditions
- **Crashes** for high speed, tilted attitude, and missing the pad
- Fuel depletion prevents further thrust
- AI state vector shape

## AI + Training

The sidebar contains training controls.

- **Record human play** (Start/Stop Recording) while using WASD — include successful landings with sustained thrust or long attempts.
- **Imitate Human Demos** to pre-train via behavioral cloning (learns sustained thrust/hover from your demos).
- **Train 250 episodes** / **Train +300 more**: Runs headless simulations and performs actor-critic updates (policy gradient + value + duration) with TensorFlow.js.
- After training, click **AI Control** (or press SPACE in-game) to watch.
- **Evaluate (test landings)** to see % success over 50 episodes.
- **Reset AI** to start over.

The model uses a duration head for long thrusts (critical for success) and is trained with curriculum and dense rewards. Success rate improves with more training and good human demos. The same `LanderPhysics` class is used for both the visible game and the AI trainer.

### Technical notes on the AI

- 8-dimensional state: `(dx_to_pad, dy, vx, vy, sin(angle), cos(angle), v_angle, fuel_norm)`
- 6 discrete actions (including pure left/right thrusters and combos)
- Duration head for hold lengths (sustained thrust)
- Policy network outputs logits → softmax sampling
- Training maximizes expected discounted return with normalized advantages + imitation pre-training

## Project Structure

```
.
├── index.html            # Main page + training UI
├── package.json
├── vite.config.js
├── src/
│   ├── main.js           # Phaser bootstrap + window API
│   ├── LanderPhysics.js  # ★ Pure simulation (tested, used by AI)
│   ├── scenes/
│   │   └── GameScene.js  # Rendering, input, lander drawing
│   └── ai/
│       └── LanderAI.js   # TF.js policy + episode runner + trainer
└── tests/
    └── LanderPhysics.test.js
```

## Building for production

```bash
npm run build
npm run preview
```

## License

MIT (for this project). Phaser and TensorFlow.js have their own licenses.
